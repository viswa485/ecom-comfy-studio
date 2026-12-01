"""End-to-end tests for the Typer batch runner CLI in mock mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ecom_comfy.batch_runner import app, load_catalog_csv

runner = CliRunner()


def test_batch_runner_cli_mock_end_to_end(repo_root: Path, tmp_path: Path) -> None:
    csv_path = repo_root / "data" / "catalog_sample.csv"
    workflows_dir = repo_root / "workflows"
    output_dir = tmp_path / "batch_out"

    result = runner.invoke(
        app,
        [
            "--csv",
            str(csv_path),
            "--workflows-dir",
            str(workflows_dir),
            "--output-dir",
            str(output_dir),
            "--mock",
            "--require-consent",
            "--consent-registry",
            str(repo_root / "data" / "consent_registry.demo.json"),
            "--lighting",
            "golden_hour",
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output

    summary_path = output_dir / "batch_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 3 SKUs x 3 workflows = 9 generated assets
    assert summary["total_jobs"] == 9
    assert summary["total_assets"] == 9
    assert summary["mock_mode"] is True
    assert summary["duration_seconds"] >= 0
    assert summary["jobs_per_minute"] >= 0
    assert summary["counts_by_decision"]["PASS"] == 9

    for entry in summary["assets"]:
        assert Path(entry["asset_path"]).exists()
        assert Path(entry["qa_report_path"]).exists()
        assert Path(entry["provenance_path"]).exists()
        assert entry["consent_verified"] is True
        assert entry["duration_seconds"] >= 0


def test_batch_runner_require_consent_rejects_missing_consent(
    repo_root: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    bad_csv = tmp_path / "bad_catalog.csv"
    bad_csv.write_text(
        "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id\n"
        f"SKU-NOCONSENT,dresses,{sample_studio_image},rooftop shoot,NONE\n",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        [
            "--csv",
            str(bad_csv),
            "--workflows-dir",
            str(repo_root / "workflows"),
            "--output-dir",
            str(tmp_path / "out"),
            "--mock",
            "--require-consent",
        ],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)


def test_load_catalog_csv_rejects_missing_columns(tmp_path: Path) -> None:
    invalid_csv = tmp_path / "invalid.csv"
    invalid_csv.write_text("sku_id,product_category\nSKU-1,outerwear\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        load_catalog_csv(invalid_csv)


def test_batch_runner_dry_run_validates_without_writing_outputs(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "should_not_exist"
    result = runner.invoke(
        app,
        [
            "--csv",
            str(repo_root / "data" / "catalog_sample.csv"),
            "--workflows-dir",
            str(repo_root / "workflows"),
            "--output-dir",
            str(output_dir),
            "--dry-run",
            "--require-consent",
            "--consent-registry",
            str(repo_root / "data" / "consent_registry.demo.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Dry-run OK" in result.output
    assert not output_dir.exists()


@pytest.mark.asyncio
async def test_batch_runner_auto_retries_on_retry_verdict(
    repo_root: Path,
    sample_studio_image: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ecom_comfy.batch_runner import run_batch_async
    from ecom_comfy.models import QADecision, QAMetrics, QAReport

    csv_path = tmp_path / "single.csv"
    csv_path.write_text(
        "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id\n"
        f"SKU-RETRY-1,outerwear,{sample_studio_image},rooftop,CONSENT-1\n",
        encoding="utf-8",
    )

    calls = {"count": 0}

    def fake_evaluate_asset(**kwargs: object) -> QAReport:
        calls["count"] += 1
        decision = QADecision.RETRY if calls["count"] == 1 else QADecision.PASS
        return QAReport(
            sku_id="SKU-RETRY-1",
            workflow_name="01_campaign_relocation",
            reference_image_path=str(sample_studio_image),
            generated_asset_path=str(kwargs["generated_asset_path"]),
            decision=decision,
            reasons=["retry once" if decision == QADecision.RETRY else "passed on retry"],
            metrics=QAMetrics(
                ssim_garment=0.75 if decision == QADecision.RETRY else 0.95,
                color_histogram_delta=0.05,
                garment_mask_coverage=0.35,
                output_width=640,
                output_height=800,
                reference_width=640,
                reference_height=800,
                aspect_ratio_delta=0.0,
                resolution_ok=True,
                aspect_ratio_ok=True,
            ),
            thresholds={},
        )

    monkeypatch.setattr("ecom_comfy.batch_runner.evaluate_asset", fake_evaluate_asset)
    summary = await run_batch_async(
        csv_path=csv_path,
        workflows_dir=repo_root / "workflows",
        output_dir=tmp_path / "out",
        selected_workflows=["01_campaign_relocation"],
        mock=True,
        max_retries=2,
    )
    assert calls["count"] == 2
    assert summary.total_assets == 1
    assert summary.assets[0].attempts == 2
    assert summary.assets[0].qa_decision == QADecision.PASS
