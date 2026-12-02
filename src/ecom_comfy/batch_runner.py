"""Typer CLI orchestrating batch fashion GenAI generation, QA gating, and provenance."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from PIL import Image
from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from ecom_comfy.comfy_client import ComfyClient, load_workflow
from ecom_comfy.consent import verify_consent, workflow_consent_purpose
from ecom_comfy.models import CatalogItem, LightingPresetName, QADecision
from ecom_comfy.provenance import (
    build_provenance_manifest,
    record_human_review,
    verify_human_approval,
    write_provenance_manifest,
)
from ecom_comfy.qa_gate import QAThresholds, evaluate_asset, write_qa_report
from ecom_comfy.report import render_batch_html_report
from ecom_comfy.segmentation import (
    MODEL_CONFIGS,
    load_binary_mask,
    refine_mask_file,
    run_live_segmentation_benchmark,
    write_benchmark_markdown,
)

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
    segmentation_model: str | None = None
    segmentation_mask_path: str | None = None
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
            raise ValueError(f"Catalog CSV missing required columns: {', '.join(sorted(missing))}")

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
    if not items:
        raise ValueError(f"Catalog CSV contains no data rows: {csv_path}")

    seen_skus: set[str] = set()
    duplicates: set[str] = set()
    for item in items:
        normalized_sku = item.sku_id.casefold()
        if normalized_sku in seen_skus:
            duplicates.add(item.sku_id)
        seen_skus.add(normalized_sku)
    if duplicates:
        raise ValueError(
            "Catalog CSV contains duplicate SKU identifiers (case-insensitive): "
            + ", ".join(sorted(duplicates))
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


def _workflow_auxiliary_input_names(
    workflow_path: Path,
    workflow: dict[str, Any] | None = None,
) -> set[str]:
    """Return static LoadImage filenames other than the main catalog image."""
    loaded = workflow if workflow is not None else load_workflow(workflow_path)
    return {
        str(node.get("inputs", {}).get("image"))
        for node in loaded.values()
        if node.get("class_type") == "LoadImage"
        and isinstance(node.get("inputs", {}).get("image"), str)
        and node.get("_meta", {}).get("ecom_param") != "input_image"
    }


def validate_batch_inputs(
    *,
    csv_path: Path,
    workflows_dir: Path,
    selected_workflows: list[str] | None = None,
    require_consent: bool = False,
    consent_registry_path: Path | None = None,
    segmentation_mask_dir: Path | None = None,
    workflow_inputs_dir: Path | None = None,
) -> tuple[list[CatalogItem], list[Path]]:
    """Validate CSV rows, studio image paths, workflow JSONs, and consent policy."""
    catalog_items = load_catalog_csv(csv_path)
    workflow_paths = discover_workflows(workflows_dir, selected_workflows)

    if segmentation_mask_dir is not None:
        if not segmentation_mask_dir.is_dir():
            raise FileNotFoundError(
                f"Segmentation mask directory not found: {segmentation_mask_dir}"
            )
        missing_masks = [
            f"{item.sku_id} ({segmentation_mask_dir / (item.sku_id + '.png')})"
            for item in catalog_items
            if not (segmentation_mask_dir / f"{item.sku_id}.png").is_file()
        ]
        if missing_masks:
            raise FileNotFoundError("Missing segmentation mask(s): " + ", ".join(missing_masks))
        invalid_masks: list[str] = []
        for item in catalog_items:
            mask_path = segmentation_mask_dir / f"{item.sku_id}.png"
            try:
                mask = load_binary_mask(mask_path)
                if not mask.any():
                    invalid_masks.append(f"{item.sku_id} ({mask_path}: empty mask)")
                    continue
                if item.studio_image_path.is_file():
                    with Image.open(item.studio_image_path) as source_image:
                        expected_shape = (source_image.height, source_image.width)
                    if mask.shape != expected_shape:
                        invalid_masks.append(
                            f"{item.sku_id} ({mask_path}: dimensions {mask.shape} "
                            f"do not match source image {expected_shape})"
                        )
            except (OSError, ValueError) as exc:
                invalid_masks.append(f"{item.sku_id} ({mask_path}: {exc})")
        if invalid_masks:
            raise ValueError("Invalid segmentation mask(s): " + "; ".join(invalid_masks))

    missing_images = [
        f"{item.sku_id} ({item.studio_image_path})"
        for item in catalog_items
        if not item.studio_image_path.is_file()
    ]
    if missing_images:
        raise FileNotFoundError(f"Missing studio image file(s): {', '.join(missing_images)}")

    invalid_images: list[str] = []
    for item in catalog_items:
        try:
            with Image.open(item.studio_image_path) as source_image:
                source_image.verify()
        except (OSError, ValueError) as exc:
            invalid_images.append(f"{item.sku_id} ({item.studio_image_path}: {exc})")
    if invalid_images:
        raise ValueError("Invalid studio image file(s): " + "; ".join(invalid_images))

    loaded_workflows = {wf_path: load_workflow(wf_path) for wf_path in workflow_paths}

    if workflow_inputs_dir is not None:
        if not workflow_inputs_dir.is_dir():
            raise FileNotFoundError(
                f"Workflow auxiliary-input directory not found: {workflow_inputs_dir}"
            )
        missing_auxiliary: list[str] = []
        invalid_auxiliary: list[str] = []
        for item in catalog_items:
            for wf_path in workflow_paths:
                for filename in _workflow_auxiliary_input_names(wf_path, loaded_workflows[wf_path]):
                    if Path(filename).name != filename or filename in {"", ".", ".."}:
                        invalid_auxiliary.append(
                            f"{item.sku_id}/{wf_path.stem}: unsafe filename {filename!r}"
                        )
                        continue
                    auxiliary_path = workflow_inputs_dir / item.sku_id / wf_path.stem / filename
                    if not auxiliary_path.is_file():
                        missing_auxiliary.append(str(auxiliary_path))
                        continue
                    try:
                        with Image.open(auxiliary_path) as auxiliary_image:
                            auxiliary_image.verify()
                    except (OSError, ValueError) as exc:
                        invalid_auxiliary.append(f"{auxiliary_path}: {exc}")
        if missing_auxiliary or invalid_auxiliary:
            details = []
            if missing_auxiliary:
                details.append("missing: " + ", ".join(missing_auxiliary))
            if invalid_auxiliary:
                details.append("invalid: " + "; ".join(invalid_auxiliary))
            raise ValueError("Invalid workflow auxiliary inputs: " + " | ".join(details))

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
            raise ValueError("Consent verification failed for: " + "; ".join(unverified))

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
    segmentation_mask_dir: Path | None = None,
    segmentation_model: str = "external_comfyui_mask",
    workflow_inputs_dir: Path | None = None,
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
        segmentation_mask_dir=segmentation_mask_dir,
        workflow_inputs_dir=workflow_inputs_dir,
    )
    qa_cfg = thresholds or QAThresholds()
    batch_started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(max(1, concurrency))
    indexed_assets: list[tuple[int, list[BatchAssetSummary]]] = []
    indexed_errors: list[tuple[int, BatchErrorSummary]] = []
    total_jobs = len(catalog_items) * len(workflow_paths)
    loaded_workflows = {wf_path: load_workflow(wf_path) for wf_path in workflow_paths}

    async with ComfyClient(base_url=comfy_url, mock=mock) as client:
        runtime_stats = await client.health_check()
        runtime_system = runtime_stats.get("system") or {}
        comfyui_version = str(runtime_system.get("comfyui_version") or "unknown")

        # Fail before uploading or queuing any SKU if the target ComfyUI instance
        # does not have every node class referenced by the selected graphs.
        for workflow_path in workflow_paths:
            await client.validate_workflow_nodes(loaded_workflows[workflow_path])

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
                    segmentation_mask_path = (
                        segmentation_mask_dir / f"{item.sku_id}.png"
                        if segmentation_mask_dir is not None
                        else None
                    )
                    auxiliary_names = _workflow_auxiliary_input_names(
                        wf_path, loaded_workflows[wf_path]
                    )
                    max_attempts = max(1, 1 + max_retries)
                    try:
                        final_exec = None
                        final_reports = []
                        attempts_used = 0
                        previous_outputs: list[Path] = []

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
                                auxiliary_inputs=(
                                    {
                                        filename: (
                                            workflow_inputs_dir
                                            / item.sku_id
                                            / wf_path.stem
                                            / filename
                                        )
                                        for filename in auxiliary_names
                                    }
                                    if workflow_inputs_dir is not None
                                    else None
                                ),
                            )
                            if not exec_res.output_files:
                                raise RuntimeError(
                                    "ComfyUI execution completed without producing output files"
                                )
                            for stale_path in previous_outputs:
                                if stale_path not in exec_res.output_files and stale_path.is_file():
                                    stale_path.unlink(missing_ok=True)
                            previous_outputs = list(exec_res.output_files)
                            reports = [
                                evaluate_asset(
                                    sku_id=item.sku_id,
                                    workflow_name=wf_path.stem,
                                    reference_image_path=item.studio_image_path,
                                    generated_asset_path=asset_path,
                                    mask_path=segmentation_mask_path,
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

                        if final_exec is None or not final_reports:
                            raise RuntimeError(
                                "Workflow produced no QA-evaluable assets after execution"
                            )
                        try:
                            consent_purpose = workflow_consent_purpose(wf_path.stem)
                        except ValueError:
                            if require_consent:
                                raise
                            consent_purpose = "custom_workflow"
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
                                consent_purpose=consent_purpose,
                                comfyui_version=comfyui_version,
                                segmentation_mask_path=segmentation_mask_path,
                                segmentation_model=(
                                    segmentation_model
                                    if segmentation_mask_path is not None
                                    else None
                                ),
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
                                    segmentation_model=(
                                        segmentation_model
                                        if segmentation_mask_path is not None
                                        else None
                                    ),
                                    segmentation_mask_path=(
                                        str(segmentation_mask_path)
                                        if segmentation_mask_path is not None
                                        else None
                                    ),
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
                        indexed_errors.append(
                            (
                                idx,
                                BatchErrorSummary(
                                    sku_id=item.sku_id,
                                    workflow_name=wf_path.stem,
                                    error=str(exc),
                                ),
                            )
                        )
                        return []
                    finally:
                        progress.advance(progress_task)

            # The producer streams jobs into a bounded queue. This caps both worker
            # coroutines and queued job tuples, rather than only limiting active generation.
            worker_count = min(max(1, concurrency), total_jobs)
            job_queue: asyncio.Queue[tuple[int, CatalogItem, Path] | None] = asyncio.Queue(
                maxsize=max(1, worker_count * 2)
            )

            async def _worker() -> None:
                while True:
                    job = await job_queue.get()
                    try:
                        if job is None:
                            return
                        chunk = await _process_job(*job)
                        if chunk:
                            indexed_assets.append((job[0], chunk))
                    finally:
                        job_queue.task_done()

            async def _producer() -> None:
                for job_idx, (item, wf_path) in enumerate(
                    (item, wf_path) for item in catalog_items for wf_path in workflow_paths
                ):
                    await job_queue.put((job_idx, item, wf_path))
                for _ in range(worker_count):
                    await job_queue.put(None)

            workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
            await _producer()
            await job_queue.join()
            await asyncio.gather(*workers)

    asset_summaries = [
        entry for _, chunk in sorted(indexed_assets, key=lambda pair: pair[0]) for entry in chunk
    ]
    job_errors = [err for _, err in sorted(indexed_errors, key=lambda pair: pair[0])]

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
        if elapsed_seconds > 0
        else 0.0,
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
    if summary.errors:
        console.print("[red]Failed jobs:[/red]")
        for err in summary.errors:
            console.print(f"  - {err.sku_id} / {err.workflow_name}: {err.error}")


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
    segmentation_mask_dir: Annotated[
        Path | None,
        typer.Option(
            "--segmentation-mask-dir",
            help=(
                "Optional folder with one validated <sku_id>.png garment mask per SKU. "
                "Used by visual QA instead of the heuristic mask."
            ),
        ),
    ] = None,
    segmentation_model: Annotated[
        str,
        typer.Option(
            "--segmentation-model",
            help=(
                "Model/source label recorded in provenance when an external mask "
                "directory is supplied."
            ),
        ),
    ] = "external_comfyui_mask",
    workflow_inputs_dir: Annotated[
        Path | None,
        typer.Option(
            "--workflow-inputs-dir",
            help=(
                "Optional root directory containing per-SKU/per-workflow auxiliary images "
                "used by static ComfyUI LoadImage nodes."
            ),
        ),
    ] = None,
    ssim_pass_min: Annotated[
        float,
        typer.Option("--ssim-pass-min", help="Minimum masked garment SSIM for PASS."),
    ] = 0.85,
    ssim_retry_min: Annotated[
        float,
        typer.Option("--ssim-retry-min", help="Minimum masked garment SSIM for RETRY."),
    ] = 0.65,
    color_delta_pass_max: Annotated[
        float,
        typer.Option("--color-delta-pass-max", help="Maximum garment color delta for PASS."),
    ] = 0.15,
    color_delta_retry_max: Annotated[
        float,
        typer.Option("--color-delta-retry-max", help="Maximum garment color delta for RETRY."),
    ] = 0.30,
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
    html_report: Annotated[
        Path | None,
        typer.Option(
            "--html-report",
            help="Optional path to write a static offline HTML QA and review report.",
        ),
    ] = None,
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
            segmentation_mask_dir=segmentation_mask_dir,
            workflow_inputs_dir=workflow_inputs_dir,
        )
        console.print(
            f"[green]Dry-run OK:[/green] {len(items)} SKU(s), "
            f"{len(workflows)} workflow(s), {len(items) * len(workflows)} planned job(s)."
        )
        return

    thresholds = QAThresholds(
        ssim_pass_min=ssim_pass_min,
        ssim_retry_min=ssim_retry_min,
        color_delta_pass_max=color_delta_pass_max,
        color_delta_retry_max=color_delta_retry_max,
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
            segmentation_mask_dir=segmentation_mask_dir,
            segmentation_model=segmentation_model,
            workflow_inputs_dir=workflow_inputs_dir,
            thresholds=thresholds,
            show_progress=True,
        )
    )
    _render_summary_table(summary)
    if html_report is not None:
        report_path = render_batch_html_report(output_dir / "batch_summary.json", html_report)
        console.print(f"HTML review report: {report_path}")
    if summary.failed_jobs > 0:
        raise typer.Exit(code=1)


@app.command("report")
def report_command(
    summary_path: Annotated[
        Path,
        typer.Option("--summary", help="Path to batch_summary.json."),
    ] = Path("outputs/batch_summary.json"),
    output_html: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Destination HTML path (defaults to batch_report.html next to summary).",
        ),
    ] = None,
) -> None:
    """Render a static offline HTML QA and review report from a batch summary."""
    destination = output_html or summary_path.with_name("batch_report.html")
    written = render_batch_html_report(summary_path, destination)
    console.print(f"HTML review report written to: {written}")


def _reviewer_signing_key(reviewer_id: str, keys_env: str) -> bytes:
    """Load a per-reviewer HMAC key from a JSON environment-variable mapping."""
    raw_mapping = os.environ.get(keys_env)
    if not raw_mapping:
        raise typer.BadParameter(
            f"Environment variable {keys_env!r} is not set; configure a per-reviewer key map"
        )
    try:
        key_mapping = json.loads(raw_mapping)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"{keys_env!r} must contain a valid JSON object") from exc
    if not isinstance(key_mapping, dict):
        raise typer.BadParameter(f"{keys_env!r} must contain a JSON object")
    secret = key_mapping.get(reviewer_id)
    if not isinstance(secret, str) or not secret:
        raise typer.BadParameter(f"No signing key is configured for reviewer id {reviewer_id!r}")
    signing_key = secret.encode("utf-8")
    if len(signing_key) < 32:
        raise typer.BadParameter(
            f"Signing key for reviewer {reviewer_id!r} must be at least 32 bytes"
        )
    return signing_key


@app.command("review-asset")
def review_asset(
    manifest_path: Annotated[
        Path,
        typer.Option("--manifest", help="Path to the asset provenance JSON manifest."),
    ],
    reviewer_id: Annotated[
        str,
        typer.Option("--reviewer-id", help="Reviewer id mapped to a unique secret key."),
    ],
    decision: Annotated[
        str,
        typer.Option("--decision", help="Review decision: approve or reject."),
    ],
    reason: Annotated[
        str,
        typer.Option("--reason", help="Required review rationale recorded in the audit trail."),
    ],
    keys_env: Annotated[
        str,
        typer.Option(
            "--keys-env",
            help="Environment variable containing a JSON map of reviewer ids to unique secrets.",
        ),
    ] = "ECOM_REVIEWER_KEYS_JSON",
) -> None:
    """Record a signed approval/rejection bound to the exact output file hash."""
    normalized_decision = decision.strip().lower()
    if normalized_decision not in {"approve", "reject"}:
        raise typer.BadParameter("--decision must be either 'approve' or 'reject'")
    signing_key = _reviewer_signing_key(reviewer_id, keys_env)
    manifest = record_human_review(
        manifest_path,
        reviewer_id=reviewer_id,
        decision=normalized_decision,  # type: ignore[arg-type]
        reason=reason,
        signing_key=signing_key,
    )
    console.print(
        f"Review recorded: [bold]{manifest.release_status}[/bold] for asset {manifest.asset_id}"
    )


@app.command("verify-approval")
def verify_approval(
    manifest_path: Annotated[
        Path,
        typer.Option("--manifest", help="Path to the asset provenance JSON manifest."),
    ],
    reviewer_id: Annotated[
        str,
        typer.Option("--reviewer-id", help="Reviewer id whose key signed the current approval."),
    ],
    keys_env: Annotated[
        str,
        typer.Option(
            "--keys-env",
            help="Environment variable containing a JSON map of reviewer ids to unique secrets.",
        ),
    ] = "ECOM_REVIEWER_KEYS_JSON",
) -> None:
    """Verify the reviewer signature and ensure the approved output file is unchanged."""
    signing_key = _reviewer_signing_key(reviewer_id, keys_env)
    valid = verify_human_approval(
        manifest_path,
        signing_key=signing_key,
        reviewer_id=reviewer_id,
    )
    if not valid:
        console.print("[red]Approval verification failed or asset bytes changed.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Approval signature and output hash are valid.[/green]")


@app.command("benchmark-segmentation")
def benchmark_segmentation(
    images_dir: Annotated[
        Path,
        typer.Option("--images-dir", help="Directory of product images to benchmark."),
    ],
    ground_truth_dir: Annotated[
        Path,
        typer.Option("--ground-truth-dir", help="Directory of manually annotated mask PNGs."),
    ],
    workflow_dir: Annotated[
        Path,
        typer.Option(
            "--workflow-dir",
            help="Directory containing the three segmentation API workflows.",
        ),
    ] = Path("workflows/segmentation"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for masks and benchmark reports."),
    ] = Path("outputs/segmentation-benchmark"),
    comfy_url: Annotated[
        str,
        typer.Option("--comfy-url", help="Live ComfyUI server URL; mock mode is not supported."),
    ] = "http://127.0.0.1:8188",
    timeout_seconds: Annotated[
        float,
        typer.Option("--timeout-seconds", min=1.0, help="Per-workflow execution timeout."),
    ] = 600.0,
    boundary_tolerance_px: Annotated[
        int,
        typer.Option(
            "--boundary-tolerance-px",
            min=0,
            help="Boundary F1 matching tolerance in pixels.",
        ),
    ] = 2,
    model: Annotated[
        list[str] | None,
        typer.Option(
            "--model",
            help="Model id to run; repeat to select multiple. Defaults to all three.",
        ),
    ] = None,
) -> None:
    """Run a live, labelled comparison of ComfyUI garment-segmentation models."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    selected = model or list(MODEL_CONFIGS)
    unknown = sorted(set(selected) - set(MODEL_CONFIGS))
    if unknown:
        raise typer.BadParameter(f"Unknown model id(s): {', '.join(unknown)}")
    report = asyncio.run(
        run_live_segmentation_benchmark(
            images_dir=images_dir,
            ground_truth_dir=ground_truth_dir,
            workflow_dir=workflow_dir,
            output_dir=output_dir,
            comfy_url=comfy_url,
            timeout_seconds=timeout_seconds,
            boundary_tolerance_px=boundary_tolerance_px,
            model_ids=selected,
        )
    )
    markdown_path = write_benchmark_markdown(report, output_dir / "segmentation-benchmark.md")
    console.print(f"Benchmark JSON: {output_dir / 'segmentation-benchmark.json'}")
    console.print(f"Benchmark CSV: {output_dir / 'segmentation-benchmark.csv'}")
    console.print(f"Summary: {markdown_path}")
    if not report["benchmark"]["comparison_balanced"]:
        console.print("[red]Comparison incomplete: no overall model ranking was produced.[/red]")
        raise typer.Exit(code=1)
    for result in sorted(report["models"], key=lambda item: item.get("rank", 999)):
        console.print(
            f"{result.get('rank')}. {result['display_name']}: "
            f"IoU={result['mean_iou']:.4f}, Dice={result['mean_dice']:.4f}, "
            f"p50={result['median_end_to_end_seconds']}s"
        )


@app.command("refine-mask")
def refine_mask(
    input_path: Annotated[
        Path,
        typer.Option("--input", help="Input grayscale or RGB mask image."),
    ],
    output_path: Annotated[
        Path,
        typer.Option("--output", help="Output 8-bit PNG mask path."),
    ],
    min_component_area: Annotated[
        int,
        typer.Option(
            "--min-component-area",
            min=0,
            help="Remove foreground components smaller than this many pixels.",
        ),
    ] = 64,
    max_hole_area: Annotated[
        int,
        typer.Option(
            "--max-hole-area",
            min=0,
            help="Fill enclosed background holes no larger than this many pixels.",
        ),
    ] = 64,
    open_kernel_size: Annotated[
        int,
        typer.Option(
            "--open-kernel-size",
            min=0,
            help="Odd morphology opening kernel size; 0 disables.",
        ),
    ] = 0,
    close_kernel_size: Annotated[
        int,
        typer.Option(
            "--close-kernel-size",
            min=0,
            help="Odd morphology closing kernel size; 0 disables.",
        ),
    ] = 3,
    feather_radius: Annotated[
        float,
        typer.Option(
            "--feather-radius",
            min=0.0,
            help="Gaussian feather radius in pixels; 0 keeps a hard edge.",
        ),
    ] = 0.0,
) -> None:
    """Clean a segmentation mask by removing speckles and filling small holes."""
    path = refine_mask_file(
        input_path,
        output_path,
        min_component_area=min_component_area,
        max_hole_area=max_hole_area,
        open_kernel_size=open_kernel_size,
        close_kernel_size=close_kernel_size,
        feather_radius=feather_radius,
    )
    console.print(f"Refined mask saved to: {path}")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
