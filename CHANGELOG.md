# Changelog

Notable changes to Ecom Comfy Studio are documented here.

The project has not declared a stable production release. Entries remain under **Unreleased** until a tagged version is published.

## Unreleased

### Added
- Python batch orchestration for ComfyUI API workflows, deterministic offline mock execution, and per-asset QA/provenance reports.
- Five repository-owned ComfyUI nodes for brand prompts, SKU validation, consent checks, release gating, and deterministic camera motion.
- Three fashion-media workflows for campaign relocation, avatar lookbook, and still-to-motion output.
- Live fashion segmentation benchmark adapters for BiRefNet, Clothes Segment, and Fashion Segment, with labelled-mask metrics and mask refinement.
- Signed human review records (`review-asset`, `verify-approval`) with HMAC-SHA256 and hash-chained audit history.
- Static offline HTML visual QA and review report (`ecom-comfy report` and `ecom-comfy run --html-report`).
- Strict `mypy` type checking and `ruff format --check` enforcement in CI and `Makefile`.

### Changed
- Flattened repository layout to the project root, added `.gitignore`, removed committed `__pycache__` artifacts, and updated `uv.lock`.
- Enforced DAG link/cycle validation in `load_workflow`, fixed untagged positive prompt matching in `patch_workflow`, guarded `/object_info` cache initialization, and deduplicated colliding output filenames in `download_outputs`.
- Wired `CLIPVisionLoader` into `02_digital_avatar_lookbook.json` for `IPAdapterAdvanced.clip_vision`, and clamped bicubic floating-point overshoot in `EcomCameraMotion`.
- Hardened `verify_human_approval` to validate the full `approval_history` hash chain and made batch summary ordering deterministic under concurrency.
- Fixed `Makefile` targets (`dry-run`, `run-mock`, `lint`, `typecheck`, `format-check`).

### Security and operational notes
- Live ComfyUI/GPU compatibility and model quality still require target-environment validation.
- Sample consent records are synthetic demonstration fixtures only.
