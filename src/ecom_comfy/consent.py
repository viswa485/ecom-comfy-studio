"""Fail-closed consent registry validation for generated fashion assets."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConsentRecord(BaseModel):
    """Minimal consent record; evidence remains in the organization's source system."""

    model_config = ConfigDict(extra="forbid")

    consent_id: str = Field(min_length=1)
    subject_ref: str = Field(min_length=1)
    status: Literal["granted", "revoked", "pending"]
    purposes: list[str] = Field(min_length=1)
    sku_ids: list[str] = Field(min_length=1)
    granted_at: datetime
    expires_at: datetime | None = None
    evidence_ref: str = Field(min_length=1)
    source: str = Field(min_length=1)

    @field_validator("granted_at", "expires_at")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Consent timestamps must include a timezone")
        return value


class ConsentRegistry(BaseModel):
    """Versioned registry snapshot loaded from JSON."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"]
    records: list[ConsentRecord]
    metadata: dict[str, str] = Field(default_factory=dict)


class ConsentVerification(BaseModel):
    """Auditable outcome of a consent lookup."""

    verified: bool
    reason: str
    consent_id: str = ""
    sku_id: str = ""
    purpose: str = ""
    status: str = "unknown"
    subject_ref: str | None = None
    evidence_ref: str | None = None
    registry_sha256: str | None = None
    checked_at: datetime


def workflow_consent_purpose(workflow_name: str) -> str:
    """Map the repository's workflow names to explicit consent purposes."""
    name = workflow_name.lower()
    purpose_by_workflow = {
        "01_campaign_relocation": "campaign_image",
        "02_digital_avatar_lookbook": "digital_avatar",
        "03_motion_from_stills": "video_generation",
    }
    try:
        return purpose_by_workflow[name]
    except KeyError as exc:
        raise ValueError(
            f"No consent purpose is configured for workflow '{workflow_name}'"
        ) from exc


def verify_consent(
    consent_id: str,
    *,
    registry_path: Path | None,
    sku_id: str,
    purpose: str,
    now: datetime | None = None,
) -> ConsentVerification:
    """Verify a consent ID against a registry snapshot; never infer consent from ID shape."""
    checked_at = now or datetime.now(UTC)
    if checked_at.tzinfo is None:
        raise ValueError("The verification clock must be timezone-aware")

    normalized_id = consent_id.strip()
    checked_utc = checked_at.astimezone(UTC)

    def _result(
        verified: bool,
        reason: str,
        *,
        record: ConsentRecord | None = None,
        registry_sha256: str | None = None,
    ) -> ConsentVerification:
        return ConsentVerification(
            verified=verified,
            reason=reason,
            consent_id=normalized_id,
            sku_id=sku_id,
            purpose=purpose,
            status=record.status if record is not None else "unknown",
            subject_ref=record.subject_ref if record is not None else None,
            evidence_ref=record.evidence_ref if record is not None else None,
            registry_sha256=registry_sha256,
            checked_at=checked_utc,
        )

    if not normalized_id:
        return _result(False, "consent_id_missing")
    if registry_path is None:
        return _result(False, "registry_not_supplied")
    if not registry_path.is_file():
        return _result(False, "registry_file_missing")

    raw = registry_path.read_bytes()
    registry_hash = hashlib.sha256(raw).hexdigest()
    try:
        registry = ConsentRegistry.model_validate_json(raw)
    except ValueError:
        return _result(False, "registry_invalid", registry_sha256=registry_hash)

    matches = [
        record
        for record in registry.records
        if record.consent_id.casefold() == normalized_id.casefold()
    ]
    if not matches:
        return _result(False, "consent_record_not_found", registry_sha256=registry_hash)
    if len(matches) != 1:
        return _result(False, "duplicate_consent_records", registry_sha256=registry_hash)

    record = matches[0]
    if record.status != "granted":
        return _result(
            False,
            f"consent_status_{record.status}",
            record=record,
            registry_sha256=registry_hash,
        )
    if purpose not in record.purposes:
        return _result(
            False,
            "purpose_not_authorized",
            record=record,
            registry_sha256=registry_hash,
        )
    if sku_id not in record.sku_ids and "*" not in record.sku_ids:
        return _result(
            False,
            "sku_not_authorized",
            record=record,
            registry_sha256=registry_hash,
        )

    granted_at = record.granted_at.astimezone(UTC)
    if granted_at > checked_utc:
        return _result(
            False,
            "consent_not_yet_valid",
            record=record,
            registry_sha256=registry_hash,
        )
    if record.expires_at is not None and record.expires_at.astimezone(UTC) <= checked_utc:
        return _result(
            False,
            "consent_expired",
            record=record,
            registry_sha256=registry_hash,
        )

    return _result(
        True,
        "verified_against_registry",
        record=record,
        registry_sha256=registry_hash,
    )
