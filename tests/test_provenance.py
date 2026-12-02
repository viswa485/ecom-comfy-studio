"""Tests for compliance provenance manifest generation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image

from ecom_comfy.comfy_client import ComfyClient
from ecom_comfy.models import (
    CatalogItem,
    LightingPresetName,
    QADecision,
    QAMetrics,
    QAReport,
    WorkflowExecutionResult,
)
from ecom_comfy.provenance import (
    build_provenance_manifest,
    is_consent_verified,
    record_human_review,
    verify_human_approval,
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
        json.dumps(
            {
                "schema_version": "1.0",
                "records": [
                    {
                        "consent_id": "CONSENT-2026-888",
                        "subject_ref": "synthetic-test-subject",
                        "status": "granted",
                        "purposes": ["digital_avatar"],
                        "sku_ids": ["SKU-AVATAR-01"],
                        "granted_at": "2026-01-01T00:00:00Z",
                        "expires_at": "2027-01-01T00:00:00Z",
                        "evidence_ref": "TEST-FIXTURE-ONLY",
                        "source": "unit_test",
                    }
                ],
            }
        ),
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
    assert payload["release_status"] in {"AWAITING_HUMAN_APPROVAL", "QA_REVIEW_REQUIRED"}
    assert payload["seed"] == 99
    assert payload["timestamp"] == "2026-12-01T10:30:00+00:00"
    assert payload["qa_metrics"]["decision"] == qa_report.decision.value
    assert len(payload["source_image_sha256"]) == 64
    assert len(payload["output_asset_sha256"]) == 64
    assert payload["segmentation_model"] == "fashion_segment"
    assert payload["segmentation_mask_path"] == str(segmentation_mask)
    assert len(payload["segmentation_mask_sha256"]) == 64


def test_signed_human_approval_is_bound_to_manifest_and_output_hash(
    workflows_dir: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    asset_path = tmp_path / "campaign-output.png"
    asset_path.write_bytes(sample_studio_image.read_bytes())
    with Image.open(sample_studio_image) as source:
        width, height = source.size

    item = CatalogItem(
        sku_id="SKU-APPROVAL-01",
        product_category="outerwear",
        studio_image_path=sample_studio_image,
        campaign_brief="controlled campaign",
        model_consent_id="CONSENT-APPROVAL-01",
    )
    workflow_path = workflows_dir / "01_campaign_relocation.json"
    execution = WorkflowExecutionResult(
        prompt_id="mock-approval-test",
        workflow_name=workflow_path.stem,
        workflow_hash="a" * 64,
        patched_workflow_hash="b" * 64,
        seed=42,
        lighting_preset=LightingPresetName.STUDIO_SOFTBOX,
        output_files=[asset_path],
        mock_mode=True,
        patched_workflow={"1": {"class_type": "LoadImage", "inputs": {}}},
    )
    qa_report = QAReport(
        sku_id=item.sku_id,
        workflow_name=workflow_path.stem,
        reference_image_path=str(sample_studio_image),
        generated_asset_path=str(asset_path),
        garment_mask_source="provided_segmentation",
        decision=QADecision.PASS,
        metrics=QAMetrics(
            ssim_garment=1.0,
            color_histogram_delta=0.0,
            garment_mask_coverage=1.0,
            output_width=width,
            output_height=height,
            reference_width=width,
            reference_height=height,
            aspect_ratio_delta=0.0,
            sharpness_ratio=1.0,
            resolution_ok=True,
            aspect_ratio_ok=True,
        ),
        thresholds={},
    )
    registry = tmp_path / "approval-consent.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "records": [
                    {
                        "consent_id": "CONSENT-APPROVAL-01",
                        "subject_ref": "synthetic-approval-subject",
                        "status": "granted",
                        "purposes": ["campaign_image"],
                        "sku_ids": [item.sku_id],
                        "granted_at": "2026-01-01T00:00:00Z",
                        "expires_at": "2027-01-01T00:00:00Z",
                        "evidence_ref": "TEST-FIXTURE-ONLY",
                        "source": "unit_test",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest = build_provenance_manifest(
        catalog_item=item,
        workflow_path=workflow_path,
        execution_result=execution,
        output_asset_path=asset_path,
        qa_report=qa_report,
        consent_registry_path=registry,
        consent_purpose="campaign_image",
        timestamp=datetime(2026, 12, 1, 10, 30, tzinfo=UTC),
    )
    manifest_path = write_provenance_manifest(
        manifest,
        tmp_path / "campaign-output.provenance.json",
    )
    reviewer_key = b"reviewer-secret-key-material-32-bytes!!"
    signed = record_human_review(
        manifest_path,
        reviewer_id="creative-lead",
        decision="approve",
        reason="Garment, composition and campaign brief reviewed",
        signing_key=reviewer_key,
        reviewed_at=datetime(2026, 12, 1, 11, 0, tzinfo=UTC),
    )
    assert signed.human_approved is True
    assert signed.release_eligible is True
    assert signed.release_status == "APPROVED"
    assert (
        verify_human_approval(
            manifest_path,
            signing_key=reviewer_key,
            reviewer_id="creative-lead",
        )
        is True
    )

    original_manifest = manifest_path.read_text(encoding="utf-8")
    payload = json.loads(original_manifest)
    payload["consent_verified"] = False
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    assert (
        verify_human_approval(
            manifest_path,
            signing_key=reviewer_key,
            reviewer_id="creative-lead",
        )
        is False
    )

    manifest_path.write_text(original_manifest, encoding="utf-8")
    payload = json.loads(original_manifest)
    payload["approval_history"][0]["reason"] = "tampered audit event"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    assert (
        verify_human_approval(
            manifest_path,
            signing_key=reviewer_key,
            reviewer_id="creative-lead",
        )
        is False
    )

    manifest_path.write_text(original_manifest, encoding="utf-8")
    asset_path.write_bytes(b"changed output bytes")
    assert (
        verify_human_approval(
            manifest_path,
            signing_key=reviewer_key,
            reviewer_id="creative-lead",
        )
        is False
    )


def test_verify_human_approval_detects_tampering_in_earlier_history_entry(
    workflows_dir: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    import asyncio

    from ecom_comfy.provenance import record_human_review, verify_human_approval

    async def _run():
        async with ComfyClient(mock=True) as client:
            return await client.execute_workflow(
                workflows_dir / "01_campaign_relocation.json",
                input_image_path=sample_studio_image,
                prompt="studio shot",
                seed=7,
                output_dir=tmp_path / "out",
            )

    exec_res = asyncio.run(_run())
    asset_path = exec_res.output_files[0]
    import numpy as np
    from PIL import Image

    with Image.open(sample_studio_image) as source:
        width, height = source.size
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[160:680, 150:490] = 255
    mask_path = tmp_path / "mask.png"
    Image.fromarray(mask, mode="L").save(mask_path)
    qa_report = evaluate_asset(
        sku_id="SKU-HIST-1",
        workflow_name="01_campaign_relocation",
        reference_image_path=sample_studio_image,
        generated_asset_path=asset_path,
        mask_path=mask_path,
    )
    reg = tmp_path / "reg.json"
    reg.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "records": [
                    {
                        "consent_id": "C-1",
                        "subject_ref": "sub",
                        "status": "granted",
                        "purposes": ["campaign_image"],
                        "sku_ids": ["SKU-HIST-1"],
                        "granted_at": "2026-01-01T00:00:00Z",
                        "expires_at": "2027-01-01T00:00:00Z",
                        "evidence_ref": "TEST",
                        "source": "unit",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    item = CatalogItem(
        sku_id="SKU-HIST-1",
        product_category="outerwear",
        studio_image_path=sample_studio_image,
        campaign_brief="studio shot",
        model_consent_id="C-1",
    )
    manifest = build_provenance_manifest(
        catalog_item=item,
        workflow_path=workflows_dir / "01_campaign_relocation.json",
        execution_result=exec_res,
        output_asset_path=asset_path,
        qa_report=qa_report,
        consent_registry_path=reg,
        consent_purpose="campaign_image",
        timestamp=datetime(2026, 6, 1, tzinfo=UTC),
    )
    manifest_path = write_provenance_manifest(manifest, tmp_path / "hist.provenance.json")
    key = b"reviewer-secret-key-at-least-32-bytes!!"

    # First rejection, then approval -> 2 history entries
    record_human_review(
        manifest_path,
        reviewer_id="lead-1",
        decision="reject",
        reason="initial check",
        signing_key=key,
    )
    record_human_review(
        manifest_path,
        reviewer_id="lead-1",
        decision="approve",
        reason="approved on recheck",
        signing_key=key,
    )
    assert verify_human_approval(manifest_path, signing_key=key, reviewer_id="lead-1") is True

    # Tamper with the FIRST entry's asset_id without altering the second entry's link hash
    # should still fail, and also test breaking the first entry's previous_history_sha256
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["approval_history"][0]["previous_history_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    assert verify_human_approval(manifest_path, signing_key=key, reviewer_id="lead-1") is False


def test_consent_id_requires_a_registry_match(tmp_path: Path) -> None:
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "records": [
                    {
                        "consent_id": "CONSENT-AVATAR-2026-014",
                        "subject_ref": "synthetic-subject",
                        "status": "granted",
                        "purposes": ["campaign_image"],
                        "sku_ids": ["SKU-001"],
                        "granted_at": "2026-01-01T00:00:00Z",
                        "expires_at": "2027-01-01T00:00:00Z",
                        "evidence_ref": "TEST-FIXTURE-ONLY",
                        "source": "unit_test",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert is_consent_verified("CONSENT-AVATAR-2026-014") is False
    assert (
        is_consent_verified(
            "CONSENT-AVATAR-2026-014",
            registry_path=registry,
            sku_id="SKU-001",
            purpose="campaign_image",
            now=datetime(2026, 12, 1, tzinfo=UTC),
        )
        is True
    )
    assert (
        is_consent_verified(
            "CONSENT-AVATAR-2026-014",
            registry_path=registry,
            sku_id="SKU-002",
            purpose="campaign_image",
            now=datetime(2026, 12, 1, tzinfo=UTC),
        )
        is False
    )
    assert is_consent_verified("", registry_path=registry, sku_id="SKU-001") is False
    assert (
        is_consent_verified(
            "CONSENT-AVATAR-2026-014",
            registry_path=registry,
            sku_id="SKU-001",
            purpose="video_generation",
        )
        is False
    )
