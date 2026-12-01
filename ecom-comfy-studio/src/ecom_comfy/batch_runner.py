"""Typer CLI orchestrating batch fashion GenAI generation, QA gating, and provenance."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import time
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from ecom_comfy.comfy_client import ComfyClient, load_workflow
from ecom_comfy.consent import verify_consent, workflow_consent_purpose
from ecom_comfy.models import CatalogItem, LightingPresetName, QADecision
from ecom_comfy.provenance import build_provenance_manifest, write_provenance_manifest
from ecom_comfy.qa_gate import QAThresholds, evaluate_asset, write_qa_report

logger = logging.getLogger(__name__)

REQUIRED_CSV_COLUMNS = {
    "sku_id",
    "product_category",
    "studio_image_path",
    "campaign_brief",
    "model_consent_id",
}

app = typer.Typer(
    name="ecom-comfy",
    help="Batch fashion e-commerce GenAI production CLI backed by ComfyUI.",
    add_completion=False,
)
console = Console()


class BatchAssetSummary(BaseModel):
    """Summary entry for a single generated SKU-workflow asset."""

    sku_id: str
    workflow_name: str
    asset_path: str
    qa_decision: QADecision
    ssim_garment: float
    color_histogram_delta: float
    consent_verified: bool
    attempts: int = 1
    duration_seconds: float = Field(default=0.0, ge=0.0)
    qa_report_path: str
    provenance_path: str


class BatchErrorSummary(BaseModel):
    """Error entry captured when an individual SKU-workflow job fails."""

    sku_id: str
    workflow_name: str
    error: str


class BatchRunSummary(BaseModel):
    """Aggregate summary emitted at the end of a batch run."""

    catalog_csv: str
    mock_mode: bool
    lighting_preset: LightingPresetName
    total_jobs: int
    total_assets: int
    failed_jobs: int = 0
    duration_seconds: float = Field(default=0.0, ge=0.0)
    jobs_per_minute: float = Field(default=0.0, ge=0.0)
    counts_by_decision: dict[str, int]
    assets: list[BatchAssetSummary]
    errors: list[BatchErrorSummary] = Field(default_factory=list)


def _resolve_studio_image_path(raw_path: str, csv_path: Path) -> Path:
    """Resolve image path against CWD, CSV directory, or project root."""
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    for base in (csv_path.parent, csv_path.parent.parent):
        alt = base / candidate
        if alt.exists():
            return alt
    return candidate


def load_catalog_csv(csv_path: Path) -> list[CatalogItem]:
    """Parse and validate catalog rows from CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Catalog CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Catalog CSV is empty: {csv_path}")

        missing = REQUIRED_CSV_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Catalog CSV missing required columns: {', '.join(sorted(missing))}"
            )

        items: list[CatalogItem] = []
        for row in reader:
            raw_img = (row.get("studio_image_path") or "").strip()
            resolved_img = _resolve_studio_image_path(raw_img, csv_path)
            items.append(
                CatalogItem(
                    sku_id=(row.get("sku_id") or "").strip(),
                    product_category=(row.get("product_category") or "").strip(),
                    studio_image_path=resolved_img,
                    campaign_brief=(row.get("campaign_brief") or "").strip(),
                    model_consent_id=(row.get("model_consent_id") or "").strip(),
                )
            )
    return items


def discover_workflows(
    workflows_dir: Path,
    selected_workflows: list[str] | None = None,
) -> list[Path]:
    """Discover workflow JSON templates in ``workflows_dir``, optionally filtered."""
    if not workflows_dir.exists():
        raise FileNotFoundError(f"Workflows directory not found: {workflows_dir}")

    available = sorted(workflows_dir.glob("*.json"))
    if not available:
        raise FileNotFoundError(f"No .json workflow templates found in {workflows_dir}")

    if not selected_workflows:
        return available

    wanted = {name.removesuffix(".json") for name in selected_workflows}
    matched = [wf for wf in available if wf.stem in wanted]
    missing = wanted - {wf.stem for wf in matched}
    if missing:
        raise FileNotFoundError(
            f"Requested workflow(s) not found in {workflows_dir}: {', '.join(sorted(missing))}"
        )
    return matched


def validate_batch_inputs(
    *,
    csv_path: Path,
    workflows_dir: Path,
    selected_workflows: list[str] | None = None,
    require_consent: bool = False,
    consent_registry_path: Path | None = None,
) -> tuple[list[CatalogItem], list[Path]]:
    """Validate CSV rows, studio image paths, workflow JSONs, and consent policy."""
    catalog_items = load_catalog_csv(csv_path)
    workflow_paths = discover_workflows(workflows_dir, selected_workflows)

    missing_images = [
        f"{item.sku_id} ({item.studio_image_path})"
        for item in catalog_items
        if not item.studio_image_path.exists()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"Missing studio image file(s): {', '.join(missing_images)}"
        )

    for wf_path in workflow_paths:
        load_workflow(wf_path)

    if require_consent:
        if consent_registry_path is None:
            raise ValueError(
                "--require-consent needs --consent-registry; an ID string alone "
                "is not proof of consent"
            )
        unverified: list[str] = []
        for item in catalog_items:
            for wf_path in workflow_paths:
                purpose = workflow_consent_purpose(wf_path.stem)
                result = verify_consent(
                    item.model_consent_id,
                    registry_path=consent_registry_path,
                    sku_id=item.sku_id,
                    purpose=purpose,
                )
                if not result.verified:
                    unverified.append(f"{item.sku_id}/{wf_path.stem} ({result.reason})")
        if unverified:
            raise ValueError(
                "Consent verification failed for: " + "; ".join(unverified)
            )

    return catalog_items, workflow_paths


async def run_batch_async(
    *,
    csv_path: Path,
    workflows_dir: Path,
    output_dir: Path,
    selected_workflows: list[str] | None = None,
    comfy_url: str = "http://127.0.0.1:8188",
    mock: bool = False,
    seed: int = 42,
    lighting_preset: LightingPresetName = LightingPresetName.STUDIO_SOFTBOX,
    concurrency: int = 4,
    max_retries: int = 1,
    require_consent: bool = False,
    consent_registry_path: Path | None = None,
    thresholds: QAThresholds | None = None,
    show_progress: bool = False,
) -> BatchRunSummary:
    """Execute batch generation, visual QA (with auto-retry), and provenance generation."""
    catalog_items, workflow_paths = validate_batch_inputs(
        csv_path=csv_path,
        workflows_dir=workflows_dir,
        selected_workflows=selected_workflows,
        require_consent=require_consent,
        consent_registry_path=consent_registry_path,
    )
    qa_cfg = thresholds or QAThresholds()
    batch_started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(max(1, concurrency))
    asset_summaries: list[BatchAssetSummary] = []
    job_errors: list[BatchErrorSummary] = []
    total_jobs = len(catalog_items) * len(workflow_paths)

    async with ComfyClient(base_url=comfy_url, mock=mock) as client:
        if not mock:
            await client.health_check()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
            disable=not show_progress,
            transient=True,
        ) as progress:
            progress_task = progress.add_task("Running ComfyUI batch...", total=total_jobs)

            async def _process_job(
                idx: int,
                item: CatalogItem,
                wf_path: Path,
            ) -> list[BatchAssetSummary]:
                async with semaphore:
                    job_started = time.perf_counter()
                    job_dir = output_dir / item.sku_id / wf_path.stem
                    prompt = (
                        f"{item.product_category} fashion product photography, "
                        f"{item.campaign_brief}"
                    )
                    max_attempts = max(1, 1 + max_retries)
                    try:
                        final_exec = None
                        final_reports = []
                        attempts_used = 0

                        for attempt in range(1, max_attempts + 1):
                            attempts_used = attempt
                            attempt_seed = seed + idx + (attempt - 1) * 1000
                            exec_res = await client.execute_workflow(
                                wf_path,
                                input_image_path=item.studio_image_path,
                                prompt=prompt,
                                seed=attempt_seed,
                                lighting_preset=lighting_preset,
                                output_dir=job_dir,
                                filename_prefix=f"{item.sku_id}_{wf_path.stem}",
                            )
                            reports = [
                                evaluate_asset(
                                    sku_id=item.sku_id,
                                    workflow_name=wf_path.stem,
                                    reference_image_path=item.studio_image_path,
                                    generated_asset_path=asset_path,
                                    thresholds=qa_cfg,
                                )
                                for asset_path in exec_res.output_files
                            ]
                            final_exec = exec_res
                            final_reports = reports

                            needs_retry = any(r.decision == QADecision.RETRY for r in reports)
                            if not needs_retry or attempt == max_attempts:
                                break
                            logger.info(
                                "Retrying %s / %s (attempt %d/%d) after QA RETRY verdict",
                                item.sku_id,
                                wf_path.stem,
                                attempt + 1,
                                max_attempts,
                            )

                        assert final_exec is not None
                        results: list[BatchAssetSummary] = []
                        for asset_path, qa_report in zip(
                            final_exec.output_files, final_reports, strict=True
                        ):
                            qa_path = write_qa_report(
                                qa_report,
                                asset_path.with_suffix(".qa.json"),
                            )
                            manifest = build_provenance_manifest(
                                catalog_item=item,
                                workflow_path=wf_path,
                                execution_result=final_exec,
                                output_asset_path=asset_path,
                                qa_report=qa_report,
                                consent_registry_path=consent_registry_path,
                                consent_purpose=workflow_consent_purpose(wf_path.stem),
                            )
                            prov_path = write_provenance_manifest(
                                manifest,
                                asset_path.with_suffix(".provenance.json"),
                            )
                            results.append(
                                BatchAssetSummary(
                                    sku_id=item.sku_id,
                                    workflow_name=wf_path.stem,
                                    asset_path=str(asset_path),
                                    qa_decision=qa_report.decision,
                                    ssim_garment=qa_report.metrics.ssim_garment,
                                    color_histogram_delta=qa_report.metrics.color_histogram_delta,
                                    consent_verified=manifest.consent_verified,
                                    attempts=attempts_used,
                                    duration_seconds=round(time.perf_counter() - job_started, 3),
                                    qa_report_path=str(qa_path),
                                    provenance_path=str(prov_path),
                                )
                            )
                        return results
                    except Exception as exc:
                        logger.exception(
                            "Job failed for SKU=%s workflow=%s", item.sku_id, wf_path.stem
                        )
                        job_errors.append(
                            BatchErrorSummary(
                                sku_id=item.sku_id,
                                workflow_name=wf_path.stem,
                                error=str(exc),
                            )
                        )
                        return []
                    finally:
                        progress.advance(progress_task)

            tasks = [
                _process_job(job_idx, item, wf_path)
                for job_idx, (item, wf_path) in enumerate(
                    (item, wf_path) for item in catalog_items for wf_path in workflow_paths
                )
            ]
            nested = await asyncio.gather(*tasks)
            for chunk in nested:
                asset_summaries.extend(chunk)

    counts = {d.value: 0 for d in QADecision}
    for entry in asset_summaries:
        counts[entry.qa_decision.value] += 1

    elapsed_seconds = max(0.0, time.perf_counter() - batch_started)
    summary = BatchRunSummary(
        catalog_csv=str(csv_path),
        mock_mode=mock,
        lighting_preset=lighting_preset,
        total_jobs=total_jobs,
        total_assets=len(asset_summaries),
        failed_jobs=len(job_errors),
        duration_seconds=round(elapsed_seconds, 3),
        jobs_per_minute=round(total_jobs / (elapsed_seconds / 60.0), 2)
        if elapsed_seconds > 0 else 0.0,
        counts_by_decision=counts,
        assets=asset_summaries,
        errors=job_errors,
    )
    (output_dir / "batch_summary.json").write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _render_summary_table(summary: BatchRunSummary) -> None:
    """Print a concise Rich summary table of generated assets and QA verdicts."""
    table = Table(title="Ecom Comfy Studio — Batch Generation Report")
    table.add_column("SKU", style="cyan", no_wrap=True)
    table.add_column("Workflow", style="magenta")
    table.add_column("QA Decision", style="bold")
    table.add_column("SSIM", justify="right")
    table.add_column("Color Delta", justify="right")
    table.add_column("Attempts", justify="right")
    table.add_column("Consent", justify="center")

    color_map = {
        QADecision.PASS: "green",
        QADecision.RETRY: "yellow",
        QADecision.HUMAN_REVIEW: "red",
    }
    for asset in summary.assets:
        style = color_map[asset.qa_decision]
        table.add_row(
            asset.sku_id,
            asset.workflow_name,
            f"[{style}]{asset.qa_decision.value}[/{style}]",
            f"{asset.ssim_garment:.4f}",
            f"{asset.color_histogram_delta:.4f}",
            str(asset.attempts),
            "OK" if asset.consent_verified else "UNVERIFIED",
        )

    console.print(table)
    console.print(
        f"Completed {summary.total_assets} asset(s) across {summary.total_jobs} job(s) "
        f"[PASS={summary.counts_by_decision['PASS']}, "
        f"RETRY={summary.counts_by_decision['RETRY']}, "
        f"HUMAN_REVIEW={summary.counts_by_decision['HUMAN_REVIEW']}, "
        f"FAILED={summary.failed_jobs}]"
    )


@app.command()
def run(
    csv_path: Annotated[
        Path,
        typer.Option("--csv", help="Path to catalog CSV file."),
    ] = Path("data/catalog_sample.csv"),
    workflows_dir: Annotated[
        Path,
        typer.Option("--workflows-dir", help="Directory containing ComfyUI API JSON templates."),
    ] = Path("workflows"),
    workflow: Annotated[
        list[str] | None,
        typer.Option("--workflow", "-w", help="Specific workflow stem(s) to run (repeatable)."),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for generated assets and manifests."),
    ] = Path("outputs"),
    comfy_url: Annotated[
        str,
        typer.Option("--comfy-url", help="ComfyUI server base URL."),
    ] = "http://127.0.0.1:8188",
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Run deterministically without a live ComfyUI GPU server."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate CSV, images, workflows, and consent without running.",
        ),
    ] = False,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Base random seed incremented per job."),
    ] = 42,
    lighting: Annotated[
        LightingPresetName,
        typer.Option("--lighting", help="Standardized lighting preset applied to workflows."),
    ] = LightingPresetName.STUDIO_SOFTBOX,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, max=32, help="Max concurrent workflow jobs."),
    ] = 4,
    max_retries: Annotated[
        int,
        typer.Option("--max-retries", min=0, max=5, help="Automatic QA retry attempts on RETRY."),
    ] = 1,
    require_consent: Annotated[
        bool,
        typer.Option(
            "--require-consent",
            help="Abort unless each SKU/workflow has a valid registry-backed consent record.",
        ),
    ] = False,
    consent_registry_path: Annotated[
        Path | None,
        typer.Option(
            "--consent-registry",
            help=(
                "JSON consent registry. Required with --require-consent; "
                "no ID-only fallback exists."
            ),
        ),
    ] = None,
    ssim_pass_min: Annotated[
        float,
        typer.Option("--ssim-pass-min", help="Minimum masked garment SSIM for PASS."),
    ] = 0.85,
    color_delta_pass_max: Annotated[
        float,
        typer.Option("--color-delta-pass-max", help="Maximum garment color delta for PASS."),
    ] = 0.15,
    sharpness_ratio_retry_min: Annotated[
        float,
        typer.Option(
            "--sharpness-ratio-retry-min",
            help="Minimum generated/reference sharpness ratio before retry.",
        ),
    ] = 0.55,
    sharpness_ratio_review_min: Annotated[
        float,
        typer.Option(
            "--sharpness-ratio-review-min",
            help="Sharpness ratio below this level requires human review.",
        ),
    ] = 0.25,
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="Logging verbosity (DEBUG, INFO, WARNING, ERROR)."),
    ] = "WARNING",
) -> None:
    """Run batch fashion GenAI asset generation, visual QA, and provenance logging."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.WARNING),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if dry_run:
        items, workflows = validate_batch_inputs(
            csv_path=csv_path,
            workflows_dir=workflows_dir,
            selected_workflows=workflow,
            require_consent=require_consent,
            consent_registry_path=consent_registry_path,
        )
        console.print(
            f"[green]Dry-run OK:[/green] {len(items)} SKU(s), "
            f"{len(workflows)} workflow(s), {len(items) * len(workflows)} planned job(s)."
        )
        return

    thresholds = QAThresholds(
        ssim_pass_min=ssim_pass_min,
        color_delta_pass_max=color_delta_pass_max,
        sharpness_ratio_retry_min=sharpness_ratio_retry_min,
        sharpness_ratio_review_min=sharpness_ratio_review_min,
    )
    summary = asyncio.run(
        run_batch_async(
            csv_path=csv_path,
            workflows_dir=workflows_dir,
            output_dir=output_dir,
            selected_workflows=workflow,
            comfy_url=comfy_url,
            mock=mock,
            seed=seed,
            lighting_preset=lighting,
            concurrency=concurrency,
            max_retries=max_retries,
            require_consent=require_consent,
            consent_registry_path=consent_registry_path,
            thresholds=thresholds,
            show_progress=True,
        )
    )
    _render_summary_table(summary)
    if summary.failed_jobs > 0:
        raise typer.Exit(code=1)


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
