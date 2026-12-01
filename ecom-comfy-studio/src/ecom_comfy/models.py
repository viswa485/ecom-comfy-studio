"""Shared data models, enums, and lighting presets for ecom-comfy-studio."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class LightingPresetName(StrEnum):
    """Supported standardized e-commerce lighting presets."""

    STUDIO_SOFTBOX = "studio_softbox"
    GOLDEN_HOUR = "golden_hour"
    EDITORIAL_CHIAROSCURO = "editorial_chiaroscuro"
    OVERCAST_STREET = "overcast_street"


class LightingPresetConfig(BaseModel):
    """Parameters applied to relighting and prompt conditioning nodes."""

    name: LightingPresetName
    prompt_modifier: str
    color_temperature_k: int
    intensity: float = Field(ge=0.1, le=2.0)
    light_direction: str
    rgb_tint: tuple[float, float, float] = Field(
        description="Normalized RGB multiplier used in deterministic mock rendering."
    )


LIGHTING_PRESETS: dict[LightingPresetName, LightingPresetConfig] = {
    LightingPresetName.STUDIO_SOFTBOX: LightingPresetConfig(
        name=LightingPresetName.STUDIO_SOFTBOX,
        prompt_modifier=(
            "soft diffused 5600K studio softbox lighting, "
            "neutral color accuracy, clean soft shadows"
        ),
        color_temperature_k=5600,
        intensity=1.0,
        light_direction="front_45_left",
        rgb_tint=(1.0, 1.0, 1.0),
    ),
    LightingPresetName.GOLDEN_HOUR: LightingPresetConfig(
        name=LightingPresetName.GOLDEN_HOUR,
        prompt_modifier=(
            "warm 3800K golden hour directional sunlight, "
            "gentle rim light, natural outdoor glow"
        ),
        color_temperature_k=3800,
        intensity=1.15,
        light_direction="side_right_low",
        rgb_tint=(1.06, 1.0, 0.91),
    ),
    LightingPresetName.EDITORIAL_CHIAROSCURO: LightingPresetConfig(
        name=LightingPresetName.EDITORIAL_CHIAROSCURO,
        prompt_modifier=(
            "editorial chiaroscuro key light, sculpted shadows, "
            "crisp high-fashion studio contrast"
        ),
        color_temperature_k=5000,
        intensity=1.25,
        light_direction="top_45_left",
        rgb_tint=(0.98, 0.98, 1.01),
    ),
    LightingPresetName.OVERCAST_STREET: LightingPresetConfig(
        name=LightingPresetName.OVERCAST_STREET,
        prompt_modifier=(
            "cool diffused 6500K overcast street daylight, "
            "even shadowless garment illumination"
        ),
        color_temperature_k=6500,
        intensity=0.95,
        light_direction="overhead_diffused",
        rgb_tint=(0.95, 0.98, 1.04),
    ),
}


class CatalogItem(BaseModel):
    """Single SKU row parsed from the catalog CSV."""

    sku_id: str = Field(
        min_length=2,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$",
        description="Safe identifier used in filenames and output paths.",
    )
    product_category: str = Field(min_length=1)
    studio_image_path: Path
    campaign_brief: str = Field(min_length=1)
    model_consent_id: str = ""


class QADecision(StrEnum):
    """Classification output by the automated visual QA gate."""

    PASS = "PASS"
    RETRY = "RETRY"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class QAMetrics(BaseModel):
    """Quantitative visual QA metrics computed against a reference studio image."""

    ssim_garment: float = Field(ge=-1.0, le=1.0)
    color_histogram_delta: float = Field(ge=0.0, le=1.0)
    garment_mask_coverage: float = Field(ge=0.0, le=1.0)
    output_width: int = Field(ge=1)
    output_height: int = Field(ge=1)
    reference_width: int = Field(ge=1)
    reference_height: int = Field(ge=1)
    aspect_ratio_delta: float = Field(ge=0.0)
    sharpness_ratio: float = Field(default=1.0, ge=0.0)
    resolution_ok: bool
    aspect_ratio_ok: bool


class QAReport(BaseModel):
    """Structured JSON report emitted by the QA gate per generated asset."""

    sku_id: str
    workflow_name: str
    reference_image_path: str
    generated_asset_path: str
    garment_mask_path: str | None = None
    garment_mask_source: str = "heuristic_fallback"
    evaluated_frame_path: str | None = None
    decision: QADecision
    reasons: list[str] = Field(default_factory=list)
    metrics: QAMetrics
    thresholds: dict[str, float | int]


class WorkflowExecutionResult(BaseModel):
    """Result returned by ComfyClient after executing a workflow."""

    prompt_id: str
    workflow_name: str
    workflow_hash: str
    patched_workflow_hash: str
    seed: int
    lighting_preset: LightingPresetName
    output_files: list[Path]
    mock_mode: bool
    auxiliary_inputs: dict[str, dict[str, str]] = Field(default_factory=dict)
    patched_workflow: dict[str, Any] = Field(exclude=True)
