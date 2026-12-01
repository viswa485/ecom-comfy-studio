"""Tests for automated Visual QA gate thresholds and asset evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ecom_comfy.models import QADecision, QAMetrics
from ecom_comfy.qa_gate import (
    QAThresholds,
    classify_qa_metrics,
    evaluate_asset,
    write_qa_report,
)


def test_qa_gate_pass_on_faithful_output(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    with Image.open(sample_studio_image) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.int16)

    # Shift outer backdrop slightly while keeping central garment faithful
    h, w, _ = arr.shape
    out = arr.copy()
    out[:60, :] = np.clip(out[:60, :] - 25, 0, 255)
    gen_path = tmp_path / "faithful_gen.png"
    Image.fromarray(out.astype(np.uint8), mode="RGB").save(gen_path, format="PNG")

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)] = 255
    mask_path = tmp_path / "validated-garment-mask.png"
    Image.fromarray(mask, mode="L").save(mask_path)

    report = evaluate_asset(
        sku_id="SKU-TEST-01",
        workflow_name="01_campaign_relocation",
        reference_image_path=sample_studio_image,
        generated_asset_path=gen_path,
        mask_path=mask_path,
    )
    assert report.decision == QADecision.PASS
    assert report.garment_mask_source == "provided_segmentation"
    assert report.metrics.ssim_garment >= 0.85
    assert report.metrics.color_histogram_delta <= 0.15
    assert report.metrics.resolution_ok is True
    assert report.metrics.aspect_ratio_ok is True

    report_path = write_qa_report(report, tmp_path / "qa.json")
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["decision"] == "PASS"


def test_qa_fallback_heuristic_mask_cannot_authorize_pass(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    report = evaluate_asset(
        sku_id="SKU-HEURISTIC-01",
        workflow_name="01_campaign_relocation",
        reference_image_path=sample_studio_image,
        generated_asset_path=sample_studio_image,
    )
    assert report.garment_mask_source == "heuristic_fallback"
    assert report.decision == QADecision.HUMAN_REVIEW
    assert any("heuristic-mask metrics are diagnostic only" in reason for reason in report.reasons)


def test_qa_gate_escalates_low_resolution_with_severe_sharpness_loss(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    # Low-resolution image preserving aspect ratio (320x400 < 512x512)
    with Image.open(sample_studio_image) as img:
        low_res = img.resize((320, 400), Image.Resampling.BILINEAR)
        low_res_path = tmp_path / "low_res.png"
        low_res.save(low_res_path, format="PNG")

    report = evaluate_asset(
        sku_id="SKU-TEST-02",
        workflow_name="01_campaign_relocation",
        reference_image_path=sample_studio_image,
        generated_asset_path=low_res_path,
    )
    # The low-res render also loses significant sharpness, so the conservative gate
    # escalates it for human review rather than automatically retrying it.
    assert report.decision == QADecision.HUMAN_REVIEW
    assert report.metrics.resolution_ok is False
    assert any("resolution" in r.lower() for r in report.reasons)

    # Direct threshold check for moderate SSIM degradation -> RETRY
    retry_metrics = QAMetrics(
        ssim_garment=0.75,
        color_histogram_delta=0.10,
        garment_mask_coverage=0.35,
        output_width=640,
        output_height=800,
        reference_width=640,
        reference_height=800,
        aspect_ratio_delta=0.0,
        resolution_ok=True,
        aspect_ratio_ok=True,
    )
    decision, _ = classify_qa_metrics(retry_metrics, QAThresholds())
    assert decision == QADecision.RETRY


def test_qa_gate_human_review_on_severe_color_or_structure_drift(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    with Image.open(sample_studio_image) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)

    # Swap RGB channels (red garment -> cyan/blue) + invert structure
    corrupted = 255 - arr[:, :, ::-1]
    corrupted_path = tmp_path / "corrupted_gen.png"
    Image.fromarray(corrupted, mode="RGB").save(corrupted_path, format="PNG")

    report = evaluate_asset(
        sku_id="SKU-TEST-03",
        workflow_name="02_digital_avatar_lookbook",
        reference_image_path=sample_studio_image,
        generated_asset_path=corrupted_path,
    )
    assert report.decision == QADecision.HUMAN_REVIEW
    assert report.metrics.ssim_garment < 0.65 or report.metrics.color_histogram_delta > 0.30


def test_qa_thresholds_rejects_inverted_bounds() -> None:
    import pytest

    with pytest.raises(ValueError, match="ssim_retry_min"):
        QAThresholds(ssim_pass_min=0.70, ssim_retry_min=0.80)

    with pytest.raises(ValueError, match="color_delta_pass_max"):
        QAThresholds(color_delta_pass_max=0.40, color_delta_retry_max=0.20)



def test_qa_gate_uses_sharpness_and_mask_reliability() -> None:
    base = QAMetrics(
        ssim_garment=0.95,
        color_histogram_delta=0.05,
        garment_mask_coverage=0.35,
        output_width=640,
        output_height=800,
        reference_width=640,
        reference_height=800,
        aspect_ratio_delta=0.0,
        sharpness_ratio=0.40,
        resolution_ok=True,
        aspect_ratio_ok=True,
    )
    decision, reasons = classify_qa_metrics(base, QAThresholds())
    assert decision == QADecision.RETRY
    assert any("sharpness ratio" in reason.lower() for reason in reasons)

    too_blurry = base.model_copy(update={"sharpness_ratio": 0.10})
    decision, _ = classify_qa_metrics(too_blurry, QAThresholds())
    assert decision == QADecision.HUMAN_REVIEW

    unreliable_mask = base.model_copy(update={"garment_mask_coverage": 0.01})
    decision, reasons = classify_qa_metrics(unreliable_mask, QAThresholds())
    assert decision == QADecision.HUMAN_REVIEW
    assert any("mask coverage" in reason.lower() for reason in reasons)


def test_qa_uses_supplied_mask_and_fails_closed_on_empty_mask(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    with Image.open(sample_studio_image) as image:
        source = np.asarray(image.convert("RGB"), dtype=np.uint8)
    mask = np.zeros(source.shape[:2], dtype=np.uint8)
    mask[160:680, 150:490] = 255
    mask_path = tmp_path / "garment-mask.png"
    Image.fromarray(mask, mode="L").save(mask_path)
    output_path = tmp_path / "same.png"
    Image.fromarray(source, mode="RGB").save(output_path)

    report = evaluate_asset(
        sku_id="SKU-MASK-01",
        workflow_name="segmentation-test",
        reference_image_path=sample_studio_image,
        generated_asset_path=output_path,
        mask_path=mask_path,
    )
    assert report.garment_mask_path == str(mask_path)
    assert report.garment_mask_source == "provided_segmentation"
    assert report.metrics.garment_mask_coverage > 0.0

    empty_path = tmp_path / "empty-mask.png"
    Image.fromarray(np.zeros_like(mask), mode="L").save(empty_path)
    import pytest

    with pytest.raises(ValueError, match="mask is empty"):
        evaluate_asset(
            sku_id="SKU-MASK-02",
            workflow_name="segmentation-test",
            reference_image_path=sample_studio_image,
            generated_asset_path=output_path,
            mask_path=empty_path,
        )


def test_qa_rejects_supplied_mask_with_wrong_dimensions(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    import pytest

    with Image.open(sample_studio_image) as source:
        width, height = source.size
    wrong_size_mask = tmp_path / "wrong-size-mask.png"
    Image.fromarray(np.ones((height // 2, width // 2), dtype=np.uint8) * 255).save(
        wrong_size_mask
    )
    with pytest.raises(ValueError, match="do not match reference image dimensions"):
        evaluate_asset(
            sku_id="SKU-MASK-DIM",
            workflow_name="segmentation-test",
            reference_image_path=sample_studio_image,
            generated_asset_path=sample_studio_image,
            mask_path=wrong_size_mask,
        )
