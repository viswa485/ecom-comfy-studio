"""Automated Visual QA evaluator for fashion e-commerce GenAI outputs."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from ecom_comfy.models import QADecision, QAMetrics, QAReport

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
ANIMATED_IMAGE_EXTENSIONS = {".webp", ".gif"}


class QAThresholds(BaseModel):
    """Configurable thresholds for PASS / RETRY / HUMAN_REVIEW classification."""

    ssim_pass_min: float = Field(default=0.85, ge=0.0, le=1.0)
    ssim_retry_min: float = Field(default=0.65, ge=0.0, le=1.0)
    color_delta_pass_max: float = Field(default=0.15, ge=0.0, le=1.0)
    color_delta_retry_max: float = Field(default=0.30, ge=0.0, le=1.0)
    sharpness_ratio_retry_min: float = Field(default=0.55, ge=0.0)
    sharpness_ratio_review_min: float = Field(default=0.25, ge=0.0)
    min_mask_coverage: float = Field(default=0.03, ge=0.0, le=1.0)
    max_mask_coverage: float = Field(default=0.95, ge=0.0, le=1.0)
    min_width: int = Field(default=512, ge=1)
    min_height: int = Field(default=512, ge=1)
    max_aspect_ratio_delta: float = Field(default=0.05, ge=0.0)
    severe_aspect_ratio_delta: float = Field(default=0.25, ge=0.0)

    @model_validator(mode="after")
    def _validate_ordering(self) -> QAThresholds:
        if self.ssim_retry_min > self.ssim_pass_min:
            raise ValueError("ssim_retry_min must be <= ssim_pass_min")
        if self.color_delta_pass_max > self.color_delta_retry_max:
            raise ValueError("color_delta_pass_max must be <= color_delta_retry_max")
        if self.sharpness_ratio_review_min > self.sharpness_ratio_retry_min:
            raise ValueError("sharpness_ratio_review_min must be <= sharpness_ratio_retry_min")
        if self.min_mask_coverage >= self.max_mask_coverage:
            raise ValueError("min_mask_coverage must be < max_mask_coverage")
        if self.max_aspect_ratio_delta > self.severe_aspect_ratio_delta:
            raise ValueError("max_aspect_ratio_delta must be <= severe_aspect_ratio_delta")
        return self


def load_rgb_frame(asset_path: Path) -> np.ndarray:
    """Load an image or representative middle frame from a video/animated asset as RGB uint8."""
    if not asset_path.exists():
        raise FileNotFoundError(f"Asset not found for QA evaluation: {asset_path}")

    suffix = asset_path.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        cap = cv2.VideoCapture(str(asset_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Unable to open video asset: {asset_path}")
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            target_idx = max(0, frame_count // 2) if frame_count > 1 else 0
            if target_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise ValueError(f"Failed to read frame from video asset: {asset_path}")
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    with Image.open(asset_path) as img:
        if suffix in ANIMATED_IMAGE_EXTENSIONS and getattr(img, "is_animated", False):
            frame_count = int(getattr(img, "n_frames", 1))
            if frame_count < 1:
                raise ValueError(f"No frames found in animated asset: {asset_path}")
            img.seek(frame_count // 2)
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def extract_garment_mask(
    reference_rgb: np.ndarray,
    mask_path: Path | None = None,
) -> np.ndarray:
    """Return a boolean garment mask (True inside garment region).

    When ``mask_path`` is omitted, segments the studio garment from the studio
    backdrop using corner-estimated LAB background distance + central prior.
    """
    h, w, _ = reference_rgb.shape
    if mask_path is not None:
        if not mask_path.is_file():
            raise FileNotFoundError(f"Supplied garment mask not found: {mask_path}")
        try:
            with Image.open(mask_path) as m_img:
                if m_img.size != (w, h):
                    raise ValueError(
                        f"Supplied garment mask dimensions {m_img.size} do not match "
                        f"reference image dimensions {(w, h)}: {mask_path}"
                    )
                m_arr = np.asarray(m_img.convert("L"), dtype=np.uint8)
        except OSError as exc:
            raise ValueError(f"Unable to read supplied garment mask {mask_path}: {exc}") from exc
        mask = m_arr > 127
        if not np.any(mask):
            raise ValueError(f"Supplied garment mask is empty: {mask_path}")
        return mask

    lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    patch = max(4, min(h, w) // 16)
    corners = np.concatenate(
        [
            lab[:patch, :patch].reshape(-1, 3),
            lab[:patch, -patch:].reshape(-1, 3),
            lab[-patch:, :patch].reshape(-1, 3),
            lab[-patch:, -patch:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(corners, axis=0)
    dist = np.linalg.norm(lab - bg_lab, axis=2)

    # Central studio garment prior dampens distant corner artifacts
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    elliptical = ((yy - cy) / (0.42 * h)) ** 2 + ((xx - cx) / (0.38 * w)) ** 2
    prior = np.clip(1.25 - 0.55 * elliptical, 0.25, 1.0).astype(np.float32)

    scored = np.clip(dist * prior, 0.0, 255.0).astype(np.uint8)
    _, thresh = cv2.threshold(scored, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    mask = cleaned > 0
    coverage = float(np.mean(mask))
    if coverage < 0.05 or coverage > 0.95:
        # Deterministic studio center-garment fallback when background is flat/ambiguous
        mask = elliptical <= 0.85
    return mask


def compute_masked_ssim(
    reference_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute Wang et al. Gaussian-windowed SSIM averaged over the garment mask."""
    ref_h, ref_w = reference_rgb.shape[:2]
    if generated_rgb.shape[:2] != (ref_h, ref_w):
        generated_rgb = cv2.resize(generated_rgb, (ref_w, ref_h), interpolation=cv2.INTER_AREA)

    ref_gray = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gen_gray = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(ref_gray, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gen_gray, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(ref_gray * ref_gray, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gen_gray * gen_gray, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(ref_gray * gen_gray, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)

    if not np.any(mask):
        return float(np.clip(np.mean(ssim_map), -1.0, 1.0))
    return float(np.clip(np.mean(ssim_map[mask]), -1.0, 1.0))


def compute_masked_color_delta(
    reference_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute smoothed HSV histogram Bhattacharyya distance (0=identical, 1=disjoint) on mask."""
    ref_h, ref_w = reference_rgb.shape[:2]
    if generated_rgb.shape[:2] != (ref_h, ref_w):
        generated_rgb = cv2.resize(generated_rgb, (ref_w, ref_h), interpolation=cv2.INTER_AREA)

    ref_hsv = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2HSV)
    gen_hsv = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2HSV)
    mask_u8 = (mask.astype(np.uint8) * 255) if np.any(mask) else None

    # Soft-binned HS and V histograms avoid brittle quantization jumps on minor lighting shifts
    ref_hs = cv2.calcHist([ref_hsv], [0, 1], mask_u8, [18, 16], [0, 180, 0, 256])
    gen_hs = cv2.calcHist([gen_hsv], [0, 1], mask_u8, [18, 16], [0, 180, 0, 256])
    ref_hs_arr = np.asarray(cv2.GaussianBlur(ref_hs, (3, 3), 0.7), dtype=np.float32)
    gen_hs_arr = np.asarray(cv2.GaussianBlur(gen_hs, (3, 3), 0.7), dtype=np.float32)
    ref_hs_arr = ref_hs_arr / np.maximum(ref_hs_arr.sum(), 1e-12)
    gen_hs_arr = gen_hs_arr / np.maximum(gen_hs_arr.sum(), 1e-12)
    hs_delta = float(cv2.compareHist(ref_hs_arr, gen_hs_arr, cv2.HISTCMP_BHATTACHARYYA))

    ref_v = cv2.calcHist([ref_hsv], [2], mask_u8, [16], [0, 256])
    gen_v = cv2.calcHist([gen_hsv], [2], mask_u8, [16], [0, 256])
    ref_v_arr = np.asarray(cv2.GaussianBlur(ref_v, (3, 1), 0.7), dtype=np.float32)
    gen_v_arr = np.asarray(cv2.GaussianBlur(gen_v, (3, 1), 0.7), dtype=np.float32)
    ref_v_arr = ref_v_arr / np.maximum(ref_v_arr.sum(), 1e-12)
    gen_v_arr = gen_v_arr / np.maximum(gen_v_arr.sum(), 1e-12)
    v_delta = float(cv2.compareHist(ref_v_arr, gen_v_arr, cv2.HISTCMP_BHATTACHARYYA))

    return float(np.clip(0.75 * hs_delta + 0.25 * v_delta, 0.0, 1.0))


def compute_masked_sharpness_ratio(
    reference_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute Laplacian-variance sharpness ratio (generated / reference) on garment mask."""
    ref_h, ref_w = reference_rgb.shape[:2]
    if generated_rgb.shape[:2] != (ref_h, ref_w):
        generated_rgb = cv2.resize(generated_rgb, (ref_w, ref_h), interpolation=cv2.INTER_AREA)

    ref_gray = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY)
    gen_gray = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2GRAY)
    ref_lap = cv2.Laplacian(ref_gray, cv2.CV_64F)
    gen_lap = cv2.Laplacian(gen_gray, cv2.CV_64F)

    if np.any(mask):
        ref_var = float(np.var(ref_lap[mask]))
        gen_var = float(np.var(gen_lap[mask]))
    else:
        ref_var = float(np.var(ref_lap))
        gen_var = float(np.var(gen_lap))

    return float(gen_var / max(ref_var, 1e-6))


def classify_qa_metrics(
    metrics: QAMetrics,
    thresholds: QAThresholds,
) -> tuple[QADecision, list[str]]:
    """Classify visual QA metrics into PASS, RETRY, or HUMAN_REVIEW with reasons."""
    reasons: list[str] = []

    if not metrics.resolution_ok:
        reasons.append(
            f"Output resolution {metrics.output_width}x{metrics.output_height} is below "
            f"minimum {thresholds.min_width}x{thresholds.min_height}"
        )

    if not metrics.aspect_ratio_ok:
        reasons.append(
            f"Aspect ratio delta {metrics.aspect_ratio_delta:.4f} exceeds limit "
            f"{thresholds.max_aspect_ratio_delta:.4f}"
        )

    mask_reliable = (
        thresholds.min_mask_coverage
        <= metrics.garment_mask_coverage
        <= thresholds.max_mask_coverage
    )
    if not mask_reliable:
        reasons.append(
            f"Garment mask coverage {metrics.garment_mask_coverage:.4f} is outside "
            f"the reliable range [{thresholds.min_mask_coverage:.4f}, "
            f"{thresholds.max_mask_coverage:.4f}]"
        )

    if metrics.sharpness_ratio < thresholds.sharpness_ratio_retry_min:
        reasons.append(
            f"Sharpness ratio {metrics.sharpness_ratio:.4f} is below "
            f"{thresholds.sharpness_ratio_retry_min:.4f}"
        )

    if metrics.ssim_garment < thresholds.ssim_retry_min:
        reasons.append(
            f"Garment SSIM {metrics.ssim_garment:.4f} below critical floor "
            f"{thresholds.ssim_retry_min:.4f}"
        )
    elif metrics.ssim_garment < thresholds.ssim_pass_min:
        reasons.append(
            f"Garment SSIM {metrics.ssim_garment:.4f} below pass threshold "
            f"{thresholds.ssim_pass_min:.4f}"
        )

    if metrics.color_histogram_delta > thresholds.color_delta_retry_max:
        reasons.append(
            f"Garment color delta {metrics.color_histogram_delta:.4f} exceeds critical limit "
            f"{thresholds.color_delta_retry_max:.4f}"
        )
    elif metrics.color_histogram_delta > thresholds.color_delta_pass_max:
        reasons.append(
            f"Garment color delta {metrics.color_histogram_delta:.4f} exceeds pass limit "
            f"{thresholds.color_delta_pass_max:.4f}"
        )

    if (
        not mask_reliable
        or metrics.sharpness_ratio < thresholds.sharpness_ratio_review_min
        or metrics.ssim_garment < thresholds.ssim_retry_min
        or metrics.color_histogram_delta > thresholds.color_delta_retry_max
        or metrics.aspect_ratio_delta > thresholds.severe_aspect_ratio_delta
    ):
        return QADecision.HUMAN_REVIEW, reasons

    if (
        not metrics.resolution_ok
        or not metrics.aspect_ratio_ok
        or metrics.sharpness_ratio < thresholds.sharpness_ratio_retry_min
        or metrics.ssim_garment < thresholds.ssim_pass_min
        or metrics.color_histogram_delta > thresholds.color_delta_pass_max
    ):
        return QADecision.RETRY, reasons

    return QADecision.PASS, [
        "Configured image-quality, mask, garment-appearance, color, and geometry checks passed"
    ]


def evaluate_asset(
    *,
    sku_id: str,
    workflow_name: str,
    reference_image_path: Path,
    generated_asset_path: Path,
    mask_path: Path | None = None,
    thresholds: QAThresholds | None = None,
) -> QAReport:
    """Evaluate a generated asset against its reference studio image."""
    cfg = thresholds or QAThresholds()
    ref_rgb = load_rgb_frame(reference_image_path)
    gen_rgb = load_rgb_frame(generated_asset_path)

    ref_h, ref_w = ref_rgb.shape[:2]
    gen_h, gen_w = gen_rgb.shape[:2]

    mask = extract_garment_mask(ref_rgb, mask_path=mask_path)
    ssim_val = compute_masked_ssim(ref_rgb, gen_rgb, mask)
    color_delta = compute_masked_color_delta(ref_rgb, gen_rgb, mask)
    sharpness_ratio = compute_masked_sharpness_ratio(ref_rgb, gen_rgb, mask)

    ref_ar = ref_w / max(1, ref_h)
    gen_ar = gen_w / max(1, gen_h)
    ar_delta = abs(gen_ar - ref_ar) / ref_ar

    resolution_ok = gen_w >= cfg.min_width and gen_h >= cfg.min_height
    aspect_ratio_ok = ar_delta <= cfg.max_aspect_ratio_delta

    metrics = QAMetrics(
        ssim_garment=round(ssim_val, 6),
        color_histogram_delta=round(color_delta, 6),
        garment_mask_coverage=round(float(np.mean(mask)), 6),
        output_width=gen_w,
        output_height=gen_h,
        reference_width=ref_w,
        reference_height=ref_h,
        aspect_ratio_delta=round(ar_delta, 6),
        sharpness_ratio=round(sharpness_ratio, 6),
        resolution_ok=resolution_ok,
        aspect_ratio_ok=aspect_ratio_ok,
    )
    decision, reasons = classify_qa_metrics(metrics, cfg)

    # Pixel-space comparison is only meaningful for the campaign-relocation graph,
    # where the intended garment geometry is preserved. Avatar composition and
    # camera-motion outputs need different semantic/temporal validators.
    if workflow_name != "01_campaign_relocation":
        decision = QADecision.HUMAN_REVIEW
        reasons = [
            "No calibrated workflow-specific QA policy exists for this workflow; "
            "pixel metrics are diagnostic only and cannot authorize an automated verdict."
        ] + reasons
    elif mask_path is None:
        # The central/background heuristic is useful for reporting, but is not a
        # validated garment segmentation and must never authorize automated PASS.
        decision = QADecision.HUMAN_REVIEW
        reasons = [
            "No validated garment mask was supplied; heuristic-mask metrics are "
            "diagnostic only and require human review."
        ] + reasons

    return QAReport(
        sku_id=sku_id,
        workflow_name=workflow_name,
        reference_image_path=str(reference_image_path),
        generated_asset_path=str(generated_asset_path),
        garment_mask_path=str(mask_path) if mask_path is not None else None,
        garment_mask_source=(
            "provided_segmentation" if mask_path is not None else "heuristic_fallback"
        ),
        decision=decision,
        reasons=reasons,
        metrics=metrics,
        thresholds=cfg.model_dump(),
    )


def write_qa_report(report: QAReport, output_path: Path) -> Path:
    """Persist a structured JSON QA report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path
