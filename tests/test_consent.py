"""Tests for fail-closed, scoped and time-bounded consent verification."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from ecom_comfy.consent import verify_consent, workflow_consent_purpose


def write_registry(path: Path, **record_overrides: object) -> Path:
    record = {
        "consent_id": "CONSENT-001",
        "subject_ref": "synthetic-subject-001",
        "status": "granted",
        "purposes": ["campaign_image", "digital_avatar"],
        "sku_ids": ["SKU-001"],
        "granted_at": "2026-01-01T00:00:00Z",
        "expires_at": "2027-01-01T00:00:00Z",
        "evidence_ref": "TEST-FIXTURE-ONLY",
        "source": "unit_test",
    }
    record.update(record_overrides)
    path.write_text(
        json.dumps({"schema_version": "1.0", "records": [record]}),
        encoding="utf-8",
    )
    return path


def test_valid_registry_record_is_verified_with_audit_hash(tmp_path: Path) -> None:
    registry = write_registry(tmp_path / "registry.json")
    result = verify_consent(
        "CONSENT-001",
        registry_path=registry,
        sku_id="SKU-001",
        purpose="campaign_image",
        now=datetime(2026, 12, 1, tzinfo=UTC),
    )
    assert result.verified is True
    assert result.reason == "verified_against_registry"
    assert result.status == "granted"
    assert len(result.registry_sha256 or "") == 64


def test_unknown_missing_revoked_or_out_of_scope_consent_fails_closed(
    tmp_path: Path,
) -> None:
    registry = write_registry(tmp_path / "registry.json")
    assert (
        verify_consent(
            "UNKNOWN", registry_path=registry, sku_id="SKU-001", purpose="campaign_image"
        ).verified
        is False
    )
    assert (
        verify_consent(
            "CONSENT-001", registry_path=None, sku_id="SKU-001", purpose="campaign_image"
        ).reason
        == "registry_not_supplied"
    )
    assert (
        verify_consent(
            "CONSENT-001", registry_path=registry, sku_id="SKU-999", purpose="campaign_image"
        ).reason
        == "sku_not_authorized"
    )
    assert (
        verify_consent(
            "CONSENT-001", registry_path=registry, sku_id="SKU-001", purpose="video_generation"
        ).reason
        == "purpose_not_authorized"
    )

    revoked = write_registry(tmp_path / "revoked.json", status="revoked")
    assert (
        verify_consent(
            "CONSENT-001", registry_path=revoked, sku_id="SKU-001", purpose="campaign_image"
        ).reason
        == "consent_status_revoked"
    )


def test_expired_and_malformed_registry_fail_closed(tmp_path: Path) -> None:
    expired = write_registry(tmp_path / "expired.json", expires_at="2026-11-30T00:00:00Z")
    result = verify_consent(
        "CONSENT-001",
        registry_path=expired,
        sku_id="SKU-001",
        purpose="campaign_image",
        now=datetime(2026, 12, 1, tzinfo=UTC),
    )
    assert result.verified is False
    assert result.reason == "consent_expired"

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not-json", encoding="utf-8")
    assert (
        verify_consent(
            "CONSENT-001", registry_path=malformed, sku_id="SKU-001", purpose="campaign_image"
        ).reason
        == "registry_invalid"
    )


def test_duplicate_ids_are_ambiguous_and_rejected(tmp_path: Path) -> None:
    record = {
        "consent_id": "CONSENT-001",
        "subject_ref": "synthetic-subject",
        "status": "granted",
        "purposes": ["campaign_image"],
        "sku_ids": ["SKU-001"],
        "granted_at": "2026-01-01T00:00:00Z",
        "expires_at": None,
        "evidence_ref": "TEST-ONLY",
        "source": "unit_test",
    }
    path = tmp_path / "duplicates.json"
    path.write_text(
        json.dumps({"schema_version": "1.0", "records": [record, record]}),
        encoding="utf-8",
    )
    assert (
        verify_consent(
            "CONSENT-001", registry_path=path, sku_id="SKU-001", purpose="campaign_image"
        ).reason
        == "duplicate_consent_records"
    )


def test_workflow_purpose_is_explicit() -> None:
    assert workflow_consent_purpose("01_campaign_relocation") == "campaign_image"
    assert workflow_consent_purpose("02_digital_avatar_lookbook") == "digital_avatar"
    assert workflow_consent_purpose("03_motion_from_stills") == "video_generation"


def test_unknown_workflow_has_no_implicit_consent_purpose() -> None:
    import pytest

    with pytest.raises(ValueError, match="No consent purpose is configured"):
        workflow_consent_purpose("04_unknown_experiment")
