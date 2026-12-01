"""ComfyUI custom nodes for safer fashion-content workflows.

The module intentionally depends only on the Python standard library so it can be
installed into a ComfyUI custom_nodes directory without importing the API package.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any


def compose_brand_prompt(brand_name: str, campaign_brief: str, visual_tone: str,
                         brand_colors: str, hard_constraints: str) -> str:
    """Build a transparent, inspectable prompt from a small brand profile."""
    required = {"brand_name": brand_name.strip(), "campaign_brief": campaign_brief.strip()}
    missing = [key for key, value in required.items() if not value]
    if missing:
        raise ValueError("Missing required field(s): " + ", ".join(missing))
    parts = [
        f"Brand: {required['brand_name']}",
        f"Campaign brief: {required['campaign_brief']}",
    ]
    if visual_tone.strip():
        parts.append(f"Visual tone: {visual_tone.strip()}")
    if brand_colors.strip():
        parts.append(f"Brand color direction: {brand_colors.strip()}")
    if hard_constraints.strip():
        parts.append(f"Production constraints: {hard_constraints.strip()}")
    return "\n".join(parts)


def verify_registry_consent(registry_json: str, consent_id: str, sku_id: str,
                            purpose: str, *, now: datetime | None = None) -> tuple[bool, str]:
    """Fail-closed consent lookup used by the ComfyUI node and its unit tests."""
    if not consent_id.strip() or not sku_id.strip() or not purpose.strip():
        return False, "consent_id_sku_or_purpose_missing"
    try:
        payload = json.loads(registry_json)
    except (TypeError, json.JSONDecodeError):
        return False, "registry_json_invalid"
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0":
        return False, "registry_schema_invalid"
    records = payload.get("records")
    if not isinstance(records, list):
        return False, "registry_records_invalid"
    matches = [
        record for record in records
        if isinstance(record, dict)
        and str(record.get("consent_id", "")).casefold() == consent_id.strip().casefold()
    ]
    if len(matches) == 0:
        return False, "consent_record_not_found"
    if len(matches) != 1:
        return False, "duplicate_consent_records"
    record = matches[0]
    if record.get("status") != "granted":
        return False, "consent_not_granted"
    purposes = record.get("purposes")
    sku_ids = record.get("sku_ids")
    if not isinstance(purposes, list) or not all(isinstance(item, str) for item in purposes):
        return False, "consent_purposes_invalid"
    if not isinstance(sku_ids, list) or not all(isinstance(item, str) for item in sku_ids):
        return False, "consent_sku_scope_invalid"
    if purpose not in purposes:
        return False, "purpose_not_authorized"
    if sku_id not in sku_ids and "*" not in sku_ids:
        return False, "sku_not_authorized"
    if not isinstance(record.get("evidence_ref"), str) or not record["evidence_ref"].strip():
        return False, "consent_evidence_reference_missing"
    if not isinstance(record.get("subject_ref"), str) or not record["subject_ref"].strip():
        return False, "consent_subject_reference_missing"
    instant = now or datetime.now(UTC)
    if instant.tzinfo is None:
        return False, "verification_clock_missing_timezone"
    try:
        granted_at = datetime.fromisoformat(str(record["granted_at"]).replace("Z", "+00:00"))
        expires_raw = record.get("expires_at")
        expires_at = (
            datetime.fromisoformat(str(expires_raw).replace("Z", "+00:00"))
            if expires_raw else None
        )
    except (KeyError, TypeError, ValueError):
        return False, "consent_validity_window_invalid"
    if granted_at.tzinfo is None or (expires_at is not None and expires_at.tzinfo is None):
        return False, "consent_validity_timezone_missing"
    instant = instant.astimezone(UTC)
    if granted_at.astimezone(UTC) > instant:
        return False, "consent_not_yet_valid"
    if expires_at is not None and expires_at.astimezone(UTC) <= instant:
        return False, "consent_expired"
    return True, "verified_against_registry"


def decide_asset_release(qa_decision: str, consent_verified: bool,
                         human_approved: bool) -> tuple[bool, str, str]:
    """Require QA PASS, verified consent and explicit human approval for release."""
    decision = qa_decision.strip().upper()
    if not consent_verified:
        return False, "BLOCKED", "Consent is not verified against the supplied registry"
    if decision != "PASS":
        return False, "REVIEW_REQUIRED", f"QA decision is {decision or 'MISSING'}"
    if not human_approved:
        return False, "AWAITING_HUMAN_APPROVAL", (
            "Automated QA is not a substitute for creative approval"
        )
    return True, "RELEASE_ELIGIBLE", "QA, consent and human approval gates passed"


class EcomBrandPrompt:
    """Compose a consistent fashion campaign prompt from brand-level fields."""
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "brand_name": ("STRING", {"default": "Demo Studio"}),
            "campaign_brief": ("STRING", {"multiline": True}),
            "visual_tone": ("STRING", {"default": "premium editorial, natural light"}),
            "brand_colors": ("STRING", {"default": "preserve product reference colors"}),
            "hard_constraints": ("STRING", {
                "default": "Do not alter garment cut, pattern, logo or material"
            }),
        }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("brand_conditioned_prompt",)
    FUNCTION = "compose"
    CATEGORY = "Ecom Studio/Brand"

    def compose(self, brand_name: str, campaign_brief: str, visual_tone: str,
                brand_colors: str, hard_constraints: str) -> tuple[str]:
        return (compose_brand_prompt(
            brand_name, campaign_brief, visual_tone, brand_colors, hard_constraints
        ),)


class EcomSKUValidator:
    """Validate catalog fields before an expensive generation run."""
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "sku_id": ("STRING", {"default": "SKU-0001"}),
            "product_category": ("STRING", {"default": "outerwear"}),
            "campaign_brief": ("STRING", {"multiline": True}),
        }}
    RETURN_TYPES = ("BOOLEAN", "STRING")
    RETURN_NAMES = ("valid", "validation_report")
    FUNCTION = "validate"
    CATEGORY = "Ecom Studio/Catalog"

    def validate(self, sku_id: str, product_category: str,
                 campaign_brief: str) -> tuple[bool, str]:
        issues: list[str] = []
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,63}", sku_id.strip()):
            issues.append("sku_id must be 2-64 safe identifier characters")
        if not product_category.strip():
            issues.append("product_category is required")
        if not campaign_brief.strip():
            issues.append("campaign_brief is required")
        report = {"valid": not issues, "issues": issues, "sku_id": sku_id.strip()}
        return not issues, json.dumps(report, sort_keys=True)


class EcomConsentRegistryGate:
    """Verify consent scope and validity from an explicit registry JSON input."""
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "consent_id": ("STRING", {"default": ""}),
            "sku_id": ("STRING", {"default": ""}),
            "purpose": (["campaign_image", "digital_avatar", "video_generation"],),
            "registry_json": ("STRING", {"multiline": True}),
        }}
    RETURN_TYPES = ("BOOLEAN", "STRING")
    RETURN_NAMES = ("consent_verified", "verification_reason")
    FUNCTION = "verify"
    CATEGORY = "Ecom Studio/Governance"

    def verify(self, consent_id: str, sku_id: str, purpose: str,
               registry_json: str) -> tuple[bool, str]:
        return verify_registry_consent(registry_json, consent_id, sku_id, purpose)


class EcomAssetReleaseGate:
    """Block release until all automated checks and a human approval are present."""
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {
            "qa_decision": (["PASS", "RETRY", "HUMAN_REVIEW"],),
            "consent_verified": ("BOOLEAN", {"default": False}),
            "human_approved": ("BOOLEAN", {"default": False}),
        }}
    RETURN_TYPES = ("BOOLEAN", "STRING", "STRING")
    RETURN_NAMES = ("release_eligible", "release_status", "reason")
    FUNCTION = "evaluate"
    CATEGORY = "Ecom Studio/Release"

    def evaluate(self, qa_decision: str, consent_verified: bool,
                 human_approved: bool) -> tuple[bool, str, str]:
        return decide_asset_release(qa_decision, consent_verified, human_approved)


NODE_CLASS_MAPPINGS = {
    "EcomBrandPrompt": EcomBrandPrompt,
    "EcomSKUValidator": EcomSKUValidator,
    "EcomConsentRegistryGate": EcomConsentRegistryGate,
    "EcomAssetReleaseGate": EcomAssetReleaseGate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "EcomBrandPrompt": "Ecom Brand Prompt",
    "EcomSKUValidator": "Ecom SKU Validator",
    "EcomConsentRegistryGate": "Ecom Consent Registry Gate",
    "EcomAssetReleaseGate": "Ecom Asset Release Gate",
}
