# Ecom Comfy Studio

**A Python + ComfyUI workflow-engineering project for fashion e-commerce image and video production.**

Ecom Comfy Studio demonstrates how a node-based generative-media workflow can be wrapped in a more dependable production pipeline: catalog preflight, brand-conditioned prompts, asynchronous ComfyUI execution, configurable visual checks, registry-backed consent verification, asset provenance and a human release gate.

> **Project status:** portfolio/reference implementation. Offline tests and deterministic mock execution are provided. A live ComfyUI/GPU production run, model-specific quality calibration and deployment hardening are not claimed by this repository.

## Why this project exists

Fashion content pipelines need more than a prompt and an image model. A useful workflow must keep product details under control, make visual settings repeatable, cope with long-running jobs, identify questionable outputs, and preserve enough metadata for review.

This project explores those engineering concerns with real ComfyUI API-format workflows and a small set of custom nodes. It uses synthetic sample records and does not include client, brand or model personal data.

## What is implemented

| Area | Implementation |
| --- | --- |
| ComfyUI execution | Async Python REST/WebSocket client, job timeouts, retry handling, progress events and deterministic mock mode |
| Workflow engineering | Three parameterized API-format graphs: campaign relocation, digital-avatar lookbook and still-to-motion |
| Custom nodes | Five ComfyUI V1 nodes for SKU validation, brand prompt composition, consent checks, release gating and deterministic product camera motion |
| Batch orchestration | CSV catalog input, bounded concurrency, per-job error isolation and configurable QA retry attempts |
| Visual QA | Resolution, aspect ratio, garment-region SSIM proxy, HSV histogram distance, sharpness ratio and mask coverage |
| Consent and governance | Fail-closed registry matching by ID, SKU, purpose, status and validity window |
| Provenance | SHA-256 hashes for source image, output asset, workflow and the consent-registry snapshot |
| Release control | A generated asset is not considered releasable merely because automated QA returns PASS; explicit human approval is required |
| Engineering hygiene | Pytest suite, Ruff linting and GitHub Actions CI |

## Pipeline

```mermaid
flowchart TD
    A[Catalog CSV + studio reference] --> B[Preflight validation]
    B --> C{Consent required?}
    C -->|Yes| D[Registry: ID, SKU, purpose, status, validity]
    C -->|No| E[ComfyUI workflow]
    D -->|Verified| E
    D -->|Failed| X[Block before generation]
    E --> F[Async execution + job tracking]
    F --> G[Image or motion asset]
    G --> H[Visual QA]
    H -->|RETRY| E
    H -->|PASS / HUMAN_REVIEW| I[QA report + provenance manifest]
    I --> J{Release gate}
    J -->|QA PASS + consent + human approval| K[Release eligible]
    J -->|Anything missing| L[Hold for review]
```

The Python batch runner performs the operational checks. The ComfyUI custom-node pack exposes corresponding catalog, brand, consent and release controls for graph-based use. The release gate is intentionally conservative.

## Quick links

- [Application README](ecom-comfy-studio/README.md)
- [Architecture notes](ecom-comfy-studio/docs/architecture.md)
- [Workflow dependency map](ecom-comfy-studio/docs/workflow-dependencies.md)
- [Custom node installation](ecom-comfy-studio/custom_nodes/README.md)
- [ComfyUI workflow graphs](ecom-comfy-studio/workflows/)
- [Synthetic consent registry fixture](ecom-comfy-studio/data/consent_registry.demo.json)

## Run the offline demo

From the repository root:

```bash
cd ecom-comfy-studio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Validate the synthetic catalog and consent fixtures:

```bash
ecom-comfy --dry-run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --require-consent \
  --consent-registry data/consent_registry.demo.json
```

Run deterministic mock execution (no ComfyUI server or GPU required):

```bash
ecom-comfy \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs \
  --mock \
  --require-consent \
  --consent-registry data/consent_registry.demo.json
```

Run automated checks:

```bash
python -m pytest -q
ruff check src tests
```

> The included consent registry is explicitly synthetic test data. Never use it to authorize real people, production campaigns or client content. For a real deployment, provide a controlled registry backed by the organization's consent-management process.

## Live ComfyUI setup

The workflow JSONs reference a mix of built-in ComfyUI nodes, third-party node packs and the Ecom Studio custom node pack. Install the exact dependencies and compatible model files documented in [workflow-dependencies.md](ecom-comfy-studio/docs/workflow-dependencies.md), copy the custom node package into ComfyUI's `custom_nodes` folder, restart ComfyUI, then validate each graph in the ComfyUI UI before using the Python client.

```bash
ecom-comfy \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs-live \
  --comfy-url http://127.0.0.1:8188 \
  --require-consent \
  --consent-registry /path/to/your/approved-consent-registry.json
```

Live execution is not exercised by mock-mode tests. GPU memory, model compatibility, custom-node imports, execution throughput and generated-image quality must be measured on the target ComfyUI installation.

## Engineering boundaries

- SSIM and color-histogram values are image-comparison proxies, not semantic proof that a garment is identical.
- The default QA thresholds are starting values. They require calibration against a labelled fashion-product validation set before operational use.
- A failed or missing consent lookup is not silently converted to a verified state.
- Provenance hashes identify the exact files and registry snapshot; they do not prove that the underlying source records are legally sufficient.
- Automated QA PASS is not a creative approval. The release gate remains blocked until a human approval signal is supplied.
- Model checkpoints, third-party custom nodes and their licenses remain the responsibility of the deployment owner.

## Current development priorities

1. Smoke-test all three graphs against a pinned ComfyUI build and record exact node-pack commits and model hashes.
2. Build a labelled garment-fidelity benchmark and calibrate QA thresholds using false-accept / false-reject analysis.
3. Add a persistent human-review queue with authenticated reviewer identity, approval timestamp and immutable audit events.
4. Measure GPU utilization, queue latency, per-workflow runtime and retry rates on representative hardware.
5. Add semantic garment-region / attribute evaluation and temporal consistency scoring for video.

See the [application README](ecom-comfy-studio/README.md) for implementation details and commands.
