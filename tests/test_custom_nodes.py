"""Unit tests for Ecom Studio's self-contained ComfyUI custom nodes."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

NODE_FILE = (
    Path(__file__).resolve().parents[1] / "custom_nodes" / "ecom_studio_nodes" / "__init__.py"
)
SPEC = importlib.util.spec_from_file_location("ecom_studio_nodes", NODE_FILE)
assert SPEC is not None and SPEC.loader is not None
nodes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nodes)


def _registry(**overrides: object) -> str:
    record = {
        "consent_id": "DEMO-001",
        "subject_ref": "synthetic-subject-001",
        "status": "granted",
        "purposes": ["campaign_image"],
        "sku_ids": ["SKU-001"],
        "granted_at": "2026-01-01T00:00:00Z",
        "expires_at": "2027-01-01T00:00:00Z",
        "evidence_ref": "SYNTHETIC-DEMO-NOT-LEGAL-EVIDENCE",
        "source": "synthetic-demo-fixture",
    }
    record.update(overrides)
    return json.dumps({"schema_version": "1.0", "records": [record]})


def test_brand_prompt_composer_preserves_explicit_constraints() -> None:
    prompt = nodes.compose_brand_prompt(
        "North Star",
        "Spring outerwear on a city street",
        "quiet luxury",
        "keep exact navy and cream",
        "do not alter seams, logos or garment silhouette",
    )
    assert "Spring outerwear" in prompt
    assert "keep exact navy and cream" in prompt
    assert "do not alter seams" in prompt


def test_sku_validator_rejects_path_like_identifier() -> None:
    valid, report = nodes.EcomSKUValidator().validate("../unsafe", "outerwear", "street campaign")
    assert valid is False
    assert "safe identifier" in report


def test_consent_registry_checks_status_sku_purpose_and_expiry() -> None:
    now = datetime(2026, 12, 1, tzinfo=UTC)
    assert nodes.verify_registry_consent(
        _registry(), "DEMO-001", "SKU-001", "campaign_image", now=now
    ) == (True, "verified_against_registry")
    assert (
        nodes.verify_registry_consent(
            _registry(), "DEMO-001", "SKU-002", "campaign_image", now=now
        )[1]
        == "sku_not_authorized"
    )
    assert (
        nodes.verify_registry_consent(
            _registry(), "DEMO-001", "SKU-001", "video_generation", now=now
        )[1]
        == "purpose_not_authorized"
    )
    assert (
        nodes.verify_registry_consent(
            _registry(status="revoked"), "DEMO-001", "SKU-001", "campaign_image", now=now
        )[1]
        == "consent_not_granted"
    )
    assert (
        nodes.verify_registry_consent(
            _registry(expires_at="2026-11-30T00:00:00Z"),
            "DEMO-001",
            "SKU-001",
            "campaign_image",
            now=now,
        )[1]
        == "consent_expired"
    )
    assert (
        nodes.verify_registry_consent(
            _registry(source=""),
            "DEMO-001",
            "SKU-001",
            "campaign_image",
            now=now,
        )[1]
        == "consent_source_missing"
    )


def test_release_gate_requires_human_approval_even_after_automated_pass() -> None:
    assert nodes.decide_asset_release("PASS", True, False) == (
        False,
        "AWAITING_HUMAN_APPROVAL",
        "Automated QA is not a substitute for creative approval",
    )
    assert nodes.decide_asset_release("PASS", True, True)[0] is True
    assert nodes.decide_asset_release("PASS", False, True)[0] is False
    assert nodes.decide_asset_release("HUMAN_REVIEW", True, True)[0] is False


def test_node_mappings_expose_five_comfyui_nodes() -> None:
    assert set(nodes.NODE_CLASS_MAPPINGS) == {
        "EcomBrandPrompt",
        "EcomSKUValidator",
        "EcomConsentRegistryGate",
        "EcomAssetReleaseGate",
        "EcomCameraMotion",
    }


def test_camera_motion_creates_a_deterministic_frame_sequence() -> None:
    image = np.zeros((48, 64, 3), dtype=np.float32)
    image[12:36, 20:44, :] = 1.0
    frames = nodes.render_camera_motion(
        image,
        frame_count=5,
        zoom_start=1.0,
        zoom_end=1.12,
        pan_x_start=0.0,
        pan_x_end=0.01,
        pan_y_start=0.0,
        pan_y_end=-0.01,
        easing="ease_in_out",
    )
    assert frames.shape == (5, 48, 64, 3)
    assert np.array_equal(frames[0], image)
    assert not np.array_equal(frames[-1], image)
    assert float(frames.min()) >= 0.0
    assert float(frames.max()) <= 1.0


def test_camera_motion_rejects_unsafe_frame_counts() -> None:
    image = np.zeros((16, 16, 3), dtype=np.float32)
    import pytest

    with pytest.raises(ValueError, match="frame_count"):
        nodes.render_camera_motion(
            image,
            frame_count=1,
            zoom_start=1.0,
            zoom_end=1.1,
            pan_x_start=0.0,
            pan_x_end=0.0,
            pan_y_start=0.0,
            pan_y_end=0.0,
        )
