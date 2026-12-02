"""Audit and provenance manifest generation for generated fashion assets."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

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


class HumanApprovalRecord(BaseModel):
    """HMAC-signed reviewer decision bound to an exact generated asset hash."""

    reviewer_id: str = Field(min_length=1)
    decision: Literal["approve", "reject"]
    reason: str = Field(min_length=1)
    asset_id: str
    output_asset_sha256: str
    manifest_sha256: str
    previous_history_sha256: str
    reviewed_at: str
    signature_algorithm: Literal["HMAC-SHA256"] = "HMAC-SHA256"
    signature: str


class ProvenanceManifest(BaseModel):
    """Audit manifest; a verified flag is meaningful only relative to the registry snapshot hash."""

    schema_version: str = "1.4.0"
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
    approval_record: HumanApprovalRecord | None = None
    approval_history: list[HumanApprovalRecord] = Field(default_factory=list)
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
        compute_file_sha256(segmentation_mask_path) if segmentation_mask_path is not None else None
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


def _approval_signature_payload(record: HumanApprovalRecord) -> bytes:
    """Canonical JSON bytes signed by the reviewer's configured secret."""
    payload = record.model_dump(mode="json", exclude={"signature"})
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _manifest_asset_path(manifest_path: Path, manifest: ProvenanceManifest) -> Path:
    """Resolve the output path recorded in a manifest, including relative legacy paths."""
    asset_path = Path(manifest.output_asset_path)
    if not asset_path.is_absolute() and not asset_path.is_file():
        asset_path = manifest_path.parent / asset_path
    return asset_path


def _approval_history_sha256(history: list[dict[str, Any]]) -> str:
    """Hash the complete previous signed review history for tamper-evident chaining."""
    canonical = json.dumps(
        history,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(canonical).hexdigest()


def _review_evidence_sha256(payload: dict[str, Any]) -> str:
    """Hash immutable provenance fields while excluding mutable review status/history."""
    excluded = {
        "approval_record",
        "approval_history",
        "human_approved",
        "release_eligible",
        "release_status",
        "release_reason",
    }
    evidence = {key: value for key, value in payload.items() if key not in excluded}
    canonical = json.dumps(
        evidence,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(canonical).hexdigest()


def record_human_review(
    manifest_path: Path,
    *,
    reviewer_id: str,
    decision: Literal["approve", "reject"],
    reason: str,
    signing_key: bytes,
    reviewed_at: datetime | None = None,
) -> ProvenanceManifest:
    """Append a signed human decision to a manifest, bound to current output bytes.

    The caller must provision a distinct secret for each reviewer identity. This function
    cannot authenticate a person or replace an enterprise identity provider.
    """
    if len(signing_key) < 32:
        raise ValueError("Review signing key must contain at least 32 bytes")
    reviewer = reviewer_id.strip()
    review_reason = reason.strip()
    if not reviewer:
        raise ValueError("reviewer_id must not be empty")
    if not review_reason:
        raise ValueError("reason must not be empty")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ProvenanceManifest.model_validate(payload)
    asset_path = _manifest_asset_path(manifest_path, manifest)
    if not asset_path.is_file():
        raise FileNotFoundError(f"Generated asset not found for review: {asset_path}")
    actual_output_hash = compute_file_sha256(asset_path)
    if actual_output_hash != manifest.output_asset_sha256:
        raise ValueError("Generated asset hash changed; refusing to review a stale manifest")

    if decision == "approve":
        if not manifest.consent_verified:
            raise ValueError("Cannot approve an asset without verified consent")
        if manifest.qa_metrics.decision.value != "PASS":
            raise ValueError("Cannot approve an asset unless automated QA decision is PASS")

    timestamp = (reviewed_at or datetime.now(UTC)).astimezone(UTC).isoformat()
    unsigned_record = HumanApprovalRecord(
        reviewer_id=reviewer,
        decision=decision,
        reason=review_reason,
        asset_id=manifest.asset_id,
        output_asset_sha256=actual_output_hash,
        manifest_sha256=_review_evidence_sha256(payload),
        previous_history_sha256=_approval_history_sha256(payload.get("approval_history", [])),
        reviewed_at=timestamp,
        signature="pending",
    )
    signature = hmac.new(
        signing_key,
        _approval_signature_payload(unsigned_record),
        hashlib.sha256,
    ).hexdigest()
    record = unsigned_record.model_copy(update={"signature": signature})

    payload["approval_record"] = record.model_dump(mode="json")
    payload["approval_history"] = [
        *payload.get("approval_history", []),
        record.model_dump(mode="json"),
    ]
    approved = decision == "approve"
    payload["human_approved"] = approved
    payload["release_eligible"] = approved
    payload["release_status"] = "APPROVED" if approved else "REJECTED"
    payload["release_reason"] = (
        f"Approved by reviewer key '{reviewer}'"
        if approved
        else f"Rejected by reviewer key '{reviewer}': {review_reason}"
    )

    temporary_path = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)
    return ProvenanceManifest.model_validate(payload)


def verify_human_approval(
    manifest_path: Path,
    *,
    signing_key: bytes,
    reviewer_id: str | None = None,
) -> bool:
    """Verify reviewer signature, release gates, and that the approved output is unchanged."""
    if len(signing_key) < 32:
        raise ValueError("Review signing key must contain at least 32 bytes")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = ProvenanceManifest.model_validate(payload)
        record = manifest.approval_record
        evidence_hash = _review_evidence_sha256(payload)
        if (
            record is None
            or record.decision != "approve"
            or (reviewer_id is not None and record.reviewer_id != reviewer_id)
            or not manifest.human_approved
            or not manifest.release_eligible
            or not manifest.consent_verified
            or manifest.qa_metrics.decision.value != "PASS"
            or not manifest.approval_history
            or manifest.approval_history[-1] != record
        ):
            return False
        for idx, hist_record in enumerate(manifest.approval_history):
            expected_prev = _approval_history_sha256(
                [item.model_dump(mode="json") for item in manifest.approval_history[:idx]]
            )
            if (
                hist_record.asset_id != manifest.asset_id
                or hist_record.output_asset_sha256 != manifest.output_asset_sha256
                or hist_record.manifest_sha256 != evidence_hash
                or hist_record.previous_history_sha256 != expected_prev
            ):
                return False
        asset_path = _manifest_asset_path(manifest_path, manifest)
        if not asset_path.is_file():
            return False
        if compute_file_sha256(asset_path) != record.output_asset_sha256:
            return False
        expected = hmac.new(
            signing_key,
            _approval_signature_payload(record),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(expected, record.signature)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
