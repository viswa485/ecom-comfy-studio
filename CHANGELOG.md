# Changelog

Notable changes to Ecom Comfy Studio are documented here.

The project has not declared a stable production release. Entries remain under **Unreleased** until a tagged version is published.

## Unreleased

### Added
- Python batch orchestration for ComfyUI API workflows, deterministic offline mock execution and per-asset QA/provenance reports.
- Five repository-owned ComfyUI nodes for brand prompts, SKU validation, consent checks, release gating and deterministic camera motion.
- Three fashion-media workflows for campaign relocation, avatar lookbook and still-to-motion output.
- Live fashion segmentation benchmark adapters for BiRefNet, Clothes Segment and Fashion Segment, with labelled-mask metrics and mask refinement.
- CI checks for tests, lint, dependency consistency, package builds, sample preflight and deterministic mock execution.

### Changed
- Safe/idempotent HTTP operations use bounded retries; generation prompt submission is not automatically retried.
- Supplied segmentation masks must be non-empty and match source image dimensions.
- Catalogs reject empty data sets and duplicate SKU identifiers.

### Security and operational notes
- Live ComfyUI/GPU compatibility and model quality still require target-environment validation.
- Sample consent records are synthetic demonstration fixtures only.
