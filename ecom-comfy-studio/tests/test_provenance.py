"""Tests for compliance provenance manifest generation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ecom_comfy.comfy_client import ComfyClient
from ecom_comfy.models import CatalogItem, LightingPresetName
from ecom_comfy.provenance import (
    build_provenance_manifest,
    is_consent_verified,
    write_provenance_manifest,
)
from ecom_comfy.qa_gate import evaluate_asset


@pytest.mark.asyncio
async def test_provenance_manifest_fields_and_consent_validation(
    workflows_dir: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    wf_path = workflows_dir / "02_digital_avatar_lookbook.json"
    async with ComfyClient(mock=True) as client:
        exec_res = await client.execute_workflow(
            wf_path,
            input_image_path=sample_studio_image,
            prompt="editorial lookbook",
            seed=99,
            lighting_preset=LightingPresetName.EDITORIAL_CHIAROSCURO,
            output_dir=tmp_path / "out",
            filename_prefix="SKU-AVATAR-01",
        )

    asset_path = exec_res.output_files[0]
    qa_report = evaluate_asset(
        sku_id="SKU-AVATAR-01",
        workflow_name=wf_path.stem,
        reference_image_path=sample_studio_image,
        generated_asset_path=asset_path,
    )
    item = CatalogItem(
        sku_id="SKU-AVATAR-01",
        product_category="dresses",
        studio_image_path=sample_studio_image,
        campaign_brief="editorial lookbook",
        model_consent_id="CONSENT-2026-888",
    )

    fixed_ts = datetime(2026, 12, 1, 10, 30, 0, tzinfo=UTC)
    consent_registry = tmp_path / "consent_registry.json"
    consent_registry.write_text(
        json.dumps({
            "schema_version": "1.0",
            "records": [{
                "consent_id": "CONSENT-2026-888",
                "subject_ref": "synthetic-test-subject",
                "status": "granted",
                "purposes": ["digital_avatar"],
                "sku_ids": ["SKU-AVATAR-01"],
                "granted_at": "2026-01-01T00:00:00Z",
                "expires_at": "2027-01-01T00:00:00Z",
                "evidence_ref": "TEST-FIXTURE-ONLY",
                "source": "unit_test"
            }]
        }),
        encoding="utf-8",
    )
    segmentation_mask = tmp_path / "garment-mask.png"
    segmentation_mask.write_bytes(sample_studio_image.read_bytes())
    manifest = build_provenance_manifest(
        catalog_item=item,
        workflow_path=wf_path,
        execution_result=exec_res,
        output_asset_path=asset_path,
        qa_report=qa_report,
        consent_registry_path=consent_registry,
        consent_purpose="digital_avatar",
        segmentation_mask_path=segmentation_mask,
        segmentation_model="fashion_segment",
        timestamp=fixed_ts,
    )
    out_json = write_provenance_manifest(manifest, tmp_path / "manifest.provenance.json")
    payload = json.loads(out_json.read_text(encoding="utf-8"))

    assert payload["sku_id"] == "SKU-AVATAR-01"
    assert payload["workflow_hash"] == exec_res.workflow_hash
    assert len(payload["workflow_hash"]) == 64
    assert payload["patched_workflow_hash"] == exec_res.patched_workflow_hash
    assert payload["patched_workflow_snapshot"] == exec_res.patched_workflow
    assert payload["comfyui_version"] == "not-recorded"
    assert payload["model_consent_id"] == "CONSENT-2026-888"
    assert payload["consent_verified"] is True
    assert payload["consent_status"] == "granted"
    assert payload["consent_reason"] == "verified_against_registry"
    assert len(payload["consent_registry_sha256"]) == 64
    assert payload["consent_purpose"] == "digital_avatar"
    assert payload["human_approved"] is False
    assert payload["release_eligible"] is False
    assert payload["release_status"] in {
        "AWAITING_HUMAN_APPROVAL", "QA_REVIEW_REQUIRED"
    }
    assert payload["seed"] == 99
    assert payload["timestamp"] == "2026-12-01T10:30:00+00:00"
    assert payload["qa_metrics"]["decision"] == qa_report.decision.value
    assert len(payload["source_image_sha256"]) == 64
    assert len(payload["output_asset_sha256"]) == 64
    assert payload["segmentation_model"] == "fashion_segment"
    assert payload["segmentation_mask_path"] == str(segmentation_mask)
    assert len(payload["segmentation_mask_sha256"]) == 64


def test_consent_id_requires_a_registry_match(tmp_path: Path) -> None:
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({
            "schema_version": "1.0",
            "records": [{
                "consent_id": "CONSENT-AVATAR-2026-014",
                "subject_ref": "synthetic-subject",
                "status": "granted",
                "purposes": ["campaign_image"],
                "sku_ids": ["SKU-001"],
                "granted_at": "2026-01-01T00:00:00Z",
                "expires_at": "2027-01-01T00:00:00Z",
                "evidence_ref": "TEST-FIXTURE-ONLY",
                "source": "unit_test"
            }]
        }),
        encoding="utf-8",
    )
    assert is_consent_verified("CONSENT-AVATAR-2026-014") is False
    assert is_consent_verified(
        "CONSENT-AVATAR-2026-014",
        registry_path=registry,
        sku_id="SKU-001",
        purpose="campaign_image",
        now=datetime(2026, 12, 1, tzinfo=UTC),
    ) is True
    assert is_consent_verified(
        "CONSENT-AVATAR-2026-014",
        registry_path=registry,
        sku_id="SKU-002",
        purpose="campaign_image",
        now=datetime(2026, 12, 1, tzinfo=UTC),
    ) is False
    assert is_consent_verified("", registry_path=registry, sku_id="SKU-001") is False
    assert is_consent_verified(
        "CONSENT-AVATAR-2026-014",
        registry_path=registry,
        sku_id="SKU-001",
        purpose="video_generation",
    ) is False
