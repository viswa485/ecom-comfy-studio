"""Audit and provenance manifest generation for generated fashion assets."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ecom_comfy import __version__
from ecom_comfy.consent import verify_consent
from ecom_comfy.models import CatalogItem, QAReport, WorkflowExecutionResult


def compute_file_sha256(file_path: Path) -> str:
    """Compute a streaming SHA-256 digest for a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_consent_verified(
    model_consent_id: str,
    *,
    registry_path: Path | None = None,
    sku_id: str = "",
    purpose: str = "campaign_image",
    now: datetime | None = None,
) -> bool:
    """Return True only when a matching, in-scope, currently valid registry record exists."""
    return verify_consent(
        model_consent_id,
        registry_path=registry_path,
        sku_id=sku_id,
        purpose=purpose,
        now=now,
    ).verified


class ProvenanceManifest(BaseModel):
    """Audit manifest; a verified flag is meaningful only relative to the registry snapshot hash."""

    schema_version: str = "1.3.0"
    asset_id: str
    sku_id: str
    product_category: str
    workflow_name: str
    workflow_path: str
    workflow_hash: str
    patched_workflow_hash: str
    patched_workflow_snapshot: dict[str, Any]
    comfyui_version: str = "not-recorded"
    model_consent_id: str
    consent_verified: bool
    consent_status: str
    consent_reason: str
    consent_purpose: str
    consent_subject_ref: str | None = None
    consent_evidence_ref: str | None = None
    consent_registry_sha256: str | None = None
    human_approved: bool = False
    release_eligible: bool = False
    release_status: str
    release_reason: str
    seed: int
    lighting_preset: str
    campaign_brief: str
    timestamp: str
    source_image_path: str
    source_image_sha256: str
    segmentation_model: str | None = None
    segmentation_mask_path: str | None = None
    segmentation_mask_sha256: str | None = None
    auxiliary_inputs: dict[str, dict[str, str]] = Field(default_factory=dict)
    output_asset_path: str
    output_asset_sha256: str
    prompt_id: str
    execution_mode: str
    generator_version: str = Field(default=__version__)
    qa_metrics: QAReport


def build_provenance_manifest(
    *,
    catalog_item: CatalogItem,
    workflow_path: Path,
    execution_result: WorkflowExecutionResult,
    output_asset_path: Path,
    qa_report: QAReport,
    consent_registry_path: Path | None = None,
    consent_purpose: str = "campaign_image",
    comfyui_version: str = "not-recorded",
    segmentation_mask_path: Path | None = None,
    segmentation_model: str | None = None,
    timestamp: datetime | None = None,
) -> ProvenanceManifest:
    """Build provenance and attach the exact consent lookup outcome."""
    ts = (timestamp or datetime.now(UTC)).astimezone(UTC).isoformat()
    source_hash = compute_file_sha256(catalog_item.studio_image_path)
    output_hash = compute_file_sha256(output_asset_path)
    mask_hash = (
        compute_file_sha256(segmentation_mask_path)
        if segmentation_mask_path is not None else None
    )
    if segmentation_mask_path is not None and not segmentation_model:
        raise ValueError("segmentation_model is required when a segmentation mask is supplied")
    asset_id = hashlib.sha256(
        (
            f"{catalog_item.sku_id}:{execution_result.workflow_name}:{output_hash}:"
            f"{segmentation_model or ''}:{mask_hash or ''}"
        ).encode()
    ).hexdigest()[:24]
    consent = verify_consent(
        catalog_item.model_consent_id,
        registry_path=consent_registry_path,
        sku_id=catalog_item.sku_id,
        purpose=consent_purpose,
        now=timestamp,
    )
    if not consent.verified:
        release_status = "BLOCKED_CONSENT"
        release_reason = "Consent is not verified against the supplied registry"
    elif qa_report.decision.value != "PASS":
        release_status = "QA_REVIEW_REQUIRED"
        release_reason = f"Automated QA decision is {qa_report.decision.value}"
    else:
        release_status = "AWAITING_HUMAN_APPROVAL"
        release_reason = "Automated QA passed; explicit creative approval is still required"

    return ProvenanceManifest(
        asset_id=asset_id,
        sku_id=catalog_item.sku_id,
        product_category=catalog_item.product_category,
        workflow_name=execution_result.workflow_name,
        workflow_path=str(workflow_path),
        workflow_hash=execution_result.workflow_hash,
        patched_workflow_hash=execution_result.patched_workflow_hash,
        patched_workflow_snapshot=execution_result.patched_workflow,
        comfyui_version=comfyui_version,
        model_consent_id=catalog_item.model_consent_id.strip(),
        consent_verified=consent.verified,
        consent_status=consent.status,
        consent_reason=consent.reason,
        consent_purpose=consent.purpose,
        consent_subject_ref=consent.subject_ref,
        consent_evidence_ref=consent.evidence_ref,
        consent_registry_sha256=consent.registry_sha256,
        human_approved=False,
        release_eligible=False,
        release_status=release_status,
        release_reason=release_reason,
        seed=execution_result.seed,
        lighting_preset=execution_result.lighting_preset.value,
        campaign_brief=catalog_item.campaign_brief,
        timestamp=ts,
        source_image_path=str(catalog_item.studio_image_path),
        source_image_sha256=source_hash,
        segmentation_model=segmentation_model,
        segmentation_mask_path=(str(segmentation_mask_path) if segmentation_mask_path else None),
        segmentation_mask_sha256=mask_hash,
        auxiliary_inputs=execution_result.auxiliary_inputs,
        output_asset_path=str(output_asset_path),
        output_asset_sha256=output_hash,
        prompt_id=execution_result.prompt_id,
        execution_mode="mock" if execution_result.mock_mode else "live",
        qa_metrics=qa_report,
    )


def write_provenance_manifest(manifest: ProvenanceManifest, output_path: Path) -> Path:
    """Serialize a provenance manifest to formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path
