"""Audit and compliance provenance manifest generation for generated GenAI assets."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from ecom_comfy import __version__
from ecom_comfy.models import CatalogItem, QAReport, WorkflowExecutionResult


def compute_file_sha256(file_path: Path) -> str:
    """Compute streaming SHA-256 hex digest for a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_consent_verified(model_consent_id: str) -> bool:
    """Validate that a model consent identifier is present and non-placeholder."""
    normalized = model_consent_id.strip().upper()
    if not normalized:
        return False
    invalid_markers = {"NONE", "NULL", "N/A", "MISSING", "UNVERIFIED", "PENDING"}
    return normalized not in invalid_markers


class ProvenanceManifest(BaseModel):
    """Audit and compliance JSON manifest emitted for each generated asset."""

    schema_version: str = "1.0.0"
    asset_id: str
    sku_id: str
    product_category: str
    workflow_name: str
    workflow_path: str
    workflow_hash: str
    patched_workflow_hash: str
    model_consent_id: str
    consent_verified: bool
    seed: int
    lighting_preset: str
    campaign_brief: str
    timestamp: str
    source_image_path: str
    source_image_sha256: str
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
    timestamp: datetime | None = None,
) -> ProvenanceManifest:
    """Build a structured compliance/provenance manifest for one generated asset."""
    ts = (timestamp or datetime.now(UTC)).astimezone(UTC).isoformat()
    source_hash = compute_file_sha256(catalog_item.studio_image_path)
    output_hash = compute_file_sha256(output_asset_path)
    asset_id = hashlib.sha256(
        f"{catalog_item.sku_id}:{execution_result.workflow_name}:{output_hash}".encode()
    ).hexdigest()[:24]

    return ProvenanceManifest(
        asset_id=asset_id,
        sku_id=catalog_item.sku_id,
        product_category=catalog_item.product_category,
        workflow_name=execution_result.workflow_name,
        workflow_path=str(workflow_path),
        workflow_hash=execution_result.workflow_hash,
        patched_workflow_hash=execution_result.patched_workflow_hash,
        model_consent_id=catalog_item.model_consent_id.strip(),
        consent_verified=is_consent_verified(catalog_item.model_consent_id),
        seed=execution_result.seed,
        lighting_preset=execution_result.lighting_preset.value,
        campaign_brief=catalog_item.campaign_brief,
        timestamp=ts,
        source_image_path=str(catalog_item.studio_image_path),
        source_image_sha256=source_hash,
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
