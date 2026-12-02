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
            "run",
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
    # The offline demo intentionally supplies no labelled garment masks. The
    # conservative QA policy therefore keeps every asset in human review.
    assert summary["counts_by_decision"]["PASS"] == 0
    assert summary["counts_by_decision"]["HUMAN_REVIEW"] == 9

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
            "run",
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
            "run",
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


@pytest.mark.asyncio
async def test_batch_uses_supplied_masks_and_records_mask_provenance(
    repo_root: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    import numpy as np
    from PIL import Image

    from ecom_comfy.batch_runner import run_batch_async

    csv_path = tmp_path / "single.csv"
    csv_path.write_text(
        "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id\n"
        f"SKU-MASK-01,outerwear,{sample_studio_image},studio catalog,CONSENT-1\n",
        encoding="utf-8",
    )
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    with Image.open(sample_studio_image) as source:
        width, height = source.size

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[160:680, 150:490] = 255
    Image.fromarray(mask, mode="L").save(mask_dir / "SKU-MASK-01.png")

    summary = await run_batch_async(
        csv_path=csv_path,
        workflows_dir=repo_root / "workflows",
        output_dir=tmp_path / "out",
        selected_workflows=["01_campaign_relocation"],
        mock=True,
        segmentation_mask_dir=mask_dir,
        segmentation_model="fashion_segment",
    )

    assert summary.total_assets == 1
    asset = summary.assets[0]
    assert asset.segmentation_model == "fashion_segment"
    assert asset.segmentation_mask_path == str(mask_dir / "SKU-MASK-01.png")

    qa_payload = json.loads(Path(asset.qa_report_path).read_text(encoding="utf-8"))
    assert qa_payload["garment_mask_source"] == "provided_segmentation"
    assert qa_payload["garment_mask_path"] == str(mask_dir / "SKU-MASK-01.png")

    provenance_payload = json.loads(Path(asset.provenance_path).read_text(encoding="utf-8"))
    assert provenance_payload["segmentation_model"] == "fashion_segment"
    assert provenance_payload["segmentation_mask_path"] == str(mask_dir / "SKU-MASK-01.png")
    assert len(provenance_payload["segmentation_mask_sha256"]) == 64


@pytest.mark.asyncio
async def test_batch_preflight_validates_per_sku_workflow_inputs(
    repo_root: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    from ecom_comfy.batch_runner import validate_batch_inputs

    csv_path = tmp_path / "avatar-catalog.csv"
    csv_lines = [
        "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id",
        f"SKU-AVATAR,dresses,{sample_studio_image},lookbook,CONSENT-1",
    ]
    csv_path.write_text(chr(10).join(csv_lines) + chr(10), encoding="utf-8")
    inputs_root = tmp_path / "workflow-inputs"
    avatar_dir = inputs_root / "SKU-AVATAR" / "02_digital_avatar_lookbook"
    avatar_dir.mkdir(parents=True)
    (avatar_dir / "consented_avatar_base.png").write_bytes(sample_studio_image.read_bytes())
    (avatar_dir / "avatar_tryon_mask.png").write_bytes(sample_studio_image.read_bytes())

    items, workflows = validate_batch_inputs(
        csv_path=csv_path,
        workflows_dir=repo_root / "workflows",
        selected_workflows=["02_digital_avatar_lookbook"],
        workflow_inputs_dir=inputs_root,
    )
    assert len(items) == 1
    assert [workflow.stem for workflow in workflows] == ["02_digital_avatar_lookbook"]

    from ecom_comfy.batch_runner import run_batch_async

    summary = await run_batch_async(
        csv_path=csv_path,
        workflows_dir=repo_root / "workflows",
        output_dir=tmp_path / "avatar-batch-output",
        selected_workflows=["02_digital_avatar_lookbook"],
        mock=True,
        workflow_inputs_dir=inputs_root,
    )
    assert summary.total_assets == 1
    provenance = json.loads(Path(summary.assets[0].provenance_path).read_text(encoding="utf-8"))
    assert (
        provenance["patched_workflow_snapshot"]["3"]["inputs"]["image"]
        == "consented_avatar_base.png"
    )
    assert (
        provenance["patched_workflow_snapshot"]["5"]["inputs"]["image"] == "avatar_tryon_mask.png"
    )
    assert set(provenance["auxiliary_inputs"]) == {
        "consented_avatar_base.png",
        "avatar_tryon_mask.png",
    }
    for auxiliary in provenance["auxiliary_inputs"].values():
        assert len(auxiliary["sha256"]) == 64
        assert auxiliary["source_path"]
        assert auxiliary["comfyui_filename"]

    (avatar_dir / "avatar_tryon_mask.png").unlink()
    with pytest.raises(ValueError, match="Invalid workflow auxiliary inputs"):
        validate_batch_inputs(
            csv_path=csv_path,
            workflows_dir=repo_root / "workflows",
            selected_workflows=["02_digital_avatar_lookbook"],
            workflow_inputs_dir=inputs_root,
        )


def test_batch_preflight_rejects_empty_supplied_masks(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    import numpy as np
    from PIL import Image

    from ecom_comfy.batch_runner import validate_batch_inputs

    csv_path = repo_root / "data" / "catalog_sample.csv"
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()

    for item in load_catalog_csv(csv_path):
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8), mode="L").save(
            masks_dir / f"{item.sku_id}.png"
        )

    with pytest.raises(ValueError, match="Invalid segmentation mask"):
        validate_batch_inputs(
            csv_path=csv_path,
            workflows_dir=repo_root / "workflows",
            segmentation_mask_dir=masks_dir,
        )


def test_batch_preflight_rejects_mask_dimensions_that_do_not_match_source(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    import numpy as np
    from PIL import Image

    from ecom_comfy.batch_runner import validate_batch_inputs

    csv_path = repo_root / "data" / "catalog_sample.csv"
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()

    for index, item in enumerate(load_catalog_csv(csv_path)):
        with Image.open(item.studio_image_path) as source:
            height, width = source.height, source.width
        shape = (height - 1, width) if index == 0 else (height, width)
        mask = np.ones(shape, dtype=np.uint8) * 255
        Image.fromarray(mask, mode="L").save(masks_dir / f"{item.sku_id}.png")

    with pytest.raises(ValueError, match="dimensions .* do not match source image"):
        validate_batch_inputs(
            csv_path=csv_path,
            workflows_dir=repo_root / "workflows",
            segmentation_mask_dir=masks_dir,
        )


def test_batch_preflight_rejects_directory_instead_of_image_file(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    from ecom_comfy.batch_runner import validate_batch_inputs

    csv_path = tmp_path / "directory-source.csv"
    csv_path.write_text(
        "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id\n"
        f"SKU-DIR,outerwear,{tmp_path},studio,CONSENT-1\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing studio image file"):
        validate_batch_inputs(
            csv_path=csv_path,
            workflows_dir=repo_root / "workflows",
        )


def test_catalog_rejects_unsafe_sku_identifiers(tmp_path: Path) -> None:
    unsafe_csv = tmp_path / "unsafe.csv"
    unsafe_csv.write_text(
        "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id\n"
        "../outside,dresses,does-not-need-to-exist.png,lookbook,CONSENT-1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_catalog_csv(unsafe_csv)


def test_load_catalog_csv_rejects_empty_rows_and_duplicate_skus(tmp_path: Path) -> None:
    header = "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id\n"
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(header, encoding="utf-8")
    with pytest.raises(ValueError, match="no data rows"):
        load_catalog_csv(empty_csv)

    duplicate_csv = tmp_path / "duplicates.csv"
    duplicate_csv.write_text(
        header
        + "SKU-01,outerwear,missing.png,lookbook,CONSENT-1\n"
        + "sku-01,outerwear,missing.png,lookbook,CONSENT-2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate SKU"):
        load_catalog_csv(duplicate_csv)


@pytest.mark.asyncio
async def test_batch_counts_empty_workflow_outputs_as_failed_jobs(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ecom_comfy.batch_runner import run_batch_async
    from ecom_comfy.models import LightingPresetName, WorkflowExecutionResult

    async def execute_without_outputs(self: object, workflow_path: Path, **kwargs: object):
        return WorkflowExecutionResult(
            prompt_id="mock-empty",
            workflow_name=workflow_path.stem,
            workflow_hash="workflow-hash",
            patched_workflow_hash="patched-hash",
            seed=42,
            lighting_preset=LightingPresetName.STUDIO_SOFTBOX,
            output_files=[],
            mock_mode=True,
            patched_workflow={},
        )

    monkeypatch.setattr(
        "ecom_comfy.batch_runner.ComfyClient.execute_workflow",
        execute_without_outputs,
    )
    summary = await run_batch_async(
        csv_path=repo_root / "data" / "catalog_sample.csv",
        workflows_dir=repo_root / "workflows",
        output_dir=tmp_path / "empty-output-run",
        selected_workflows=["01_campaign_relocation"],
        mock=True,
    )
    assert summary.total_jobs == 3
    assert summary.total_assets == 0
    assert summary.failed_jobs == 3
    assert all("without producing output files" in error.error for error in summary.errors)


def test_batch_runner_supports_custom_workflow_without_require_consent(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    wf_dir = tmp_path / "custom_workflows"
    wf_dir.mkdir()
    (wf_dir / "99_custom_editorial.json").write_text(
        json.dumps(
            {
                "1": {
                    "class_type": "LoadImage",
                    "inputs": {"image": "studio.png"},
                    "_meta": {"ecom_param": "input_image"},
                },
                "2": {
                    "class_type": "SaveImage",
                    "inputs": {"images": ["1", 0], "filename_prefix": "custom"},
                    "_meta": {"ecom_param": "output_asset"},
                },
            }
        ),
        encoding="utf-8",
    )
    csv_path = tmp_path / "catalog.csv"
    csv_path.write_text(
        "sku_id,product_category,studio_image_path,campaign_brief,model_consent_id\n"
        f"SKU-CUSTOM-1,outerwear,{sample_studio_image},rooftop shoot,NONE\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    html_path = out_dir / "review.html"

    result = runner.invoke(
        app,
        [
            "run",
            "--csv",
            str(csv_path),
            "--workflows-dir",
            str(wf_dir),
            "--output-dir",
            str(out_dir),
            "--mock",
            "--html-report",
            str(html_path),
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8"))
    assert summary["total_assets"] == 1
    assert summary["failed_jobs"] == 0
    prov = json.loads(Path(summary["assets"][0]["provenance_path"]).read_text(encoding="utf-8"))
    assert prov["consent_purpose"] == "custom_workflow"
    assert prov["consent_verified"] is False
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "SKU-CUSTOM-1" in html_text
    assert "99_custom_editorial" in html_text


def test_report_command_escapes_html_and_generates_gallery(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "demo"
    run_result = runner.invoke(
        app,
        [
            "run",
            "--csv",
            str(repo_root / "data" / "catalog_sample.csv"),
            "--workflows-dir",
            str(repo_root / "workflows"),
            "--output-dir",
            str(out_dir),
            "--mock",
            "--require-consent",
            "--consent-registry",
            str(repo_root / "data" / "consent_registry.demo.json"),
        ],
    )
    assert run_result.exit_code == 0, run_result.output

    report_result = runner.invoke(
        app,
        ["report", "--summary", str(out_dir / "batch_summary.json")],
    )
    assert report_result.exit_code == 0, report_result.output
    html_file = out_dir / "batch_report.html"
    assert html_file.is_file()
    content = html_file.read_text(encoding="utf-8")
    assert "SKU-TRENCH-001" in content
    assert "01_campaign_relocation" in content


@pytest.mark.asyncio
async def test_batch_summary_ordering_is_deterministic_under_concurrency(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from ecom_comfy.batch_runner import run_batch_async
    from ecom_comfy.comfy_client import ComfyClient

    orig_execute = ComfyClient.execute_workflow

    async def staggered_execute(self: ComfyClient, workflow_path: Path, **kwargs: object):
        # Reverse completion timing so earlier SKUs finish slower than later ones.
        prefix = str(kwargs.get("filename_prefix", ""))
        if "TRENCH" in prefix:
            await asyncio.sleep(0.03)
        elif "DRESS" in prefix:
            await asyncio.sleep(0.015)
        return await orig_execute(self, workflow_path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ComfyClient, "execute_workflow", staggered_execute)
    summary = await run_batch_async(
        csv_path=repo_root / "data" / "catalog_sample.csv",
        workflows_dir=repo_root / "workflows",
        output_dir=tmp_path / "ordered",
        selected_workflows=["01_campaign_relocation"],
        mock=True,
        concurrency=3,
    )
    assert [a.sku_id for a in summary.assets] == [
        "SKU-TRENCH-001",
        "SKU-DRESS-002",
        "SKU-JACKET-003",
    ]
