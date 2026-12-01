# Ecom Comfy Studio

A Python orchestration layer and ComfyUI workflow suite for repeatable fashion e-commerce image and short-form motion generation.

> This is a portfolio/reference implementation. The mock path and automated tests are designed for offline development. A live GPU deployment, calibrated quality benchmark, and production legal review are not claimed.

## Design goals

1. Preserve product identity constraints while allowing creative background, lighting and motion changes.
2. Treat ComfyUI as an execution engine behind a Python batch/orchestration layer.
3. Make outputs inspectable through QA reports and content hashes.
4. Fail closed when an explicit consent requirement cannot be verified.
5. Keep automated quality checks separate from the final human creative approval.

## Implemented capabilities

### ComfyUI client and orchestration

- Async REST + WebSocket execution client with progress handling and timeouts.
- Retry handling for transient HTTP/server failures.
- Parameterized workflow templates, deterministic seeds and filename prefixes.
- Bounded SKU × workflow concurrency, per-job error isolation and configurable QA retries.
- Deterministic `--mock` mode for exercising the batch path without a GPU.

### Three integrated workflow graphs

| Workflow | Output intent | Key workflow elements |
| --- | --- | --- |
| `01_campaign_relocation.json` | Relocate a studio product image into an editorial campaign scene | Segmentation, lighting, Canny/ControlNet, inpainting and upscale |
| `02_digital_avatar_lookbook.json` | Build a lookbook composition around a separately supplied avatar plate | SDXL IP-Adapter Plus, OpenPose ControlNet and separately prepared alpha masks |
| `03_motion_from_stills.json` | Create a deterministic product-page motion clip from a hero still | `EcomCameraMotion` generates 48 pan/zoom frames; Video Helper Suite exports an MP4 |

Each workflow now uses the repository's `EcomBrandPrompt` custom node to apply a brand profile and dynamic campaign brief before positive-prompt encoding. Exact third-party node and model dependencies are listed in [workflow-dependencies.md](docs/workflow-dependencies.md).

### Custom ComfyUI nodes

The package in `custom_nodes/ecom_studio_nodes` contains:

- `EcomSKUValidator`: validates catalog identifiers and required campaign fields.
- `EcomBrandPrompt`: composes a readable prompt from brand tone, color direction and non-negotiable product constraints.
- `EcomConsentRegistryGate`: checks consent status, SKU, purpose and validity against explicit registry JSON.
- `EcomAssetReleaseGate`: requires QA PASS, consent verification and a human approval signal.

See [custom_nodes/README.md](custom_nodes/README.md) for installation. The nodes use ComfyUI's V1 custom-node interface and Python's standard library. Unit tests exercise their logic without importing ComfyUI.

### Visual QA

The QA gate records:

- Garment-region masked SSIM proxy.
- HSV histogram distance as a color-drift proxy.
- Output resolution and aspect-ratio delta.
- Laplacian-variance sharpness ratio.
- Garment-mask coverage as a basic segmentation reliability indicator.

Verdicts are `PASS`, `RETRY` or `HUMAN_REVIEW`. Sharpness and mask reliability now participate in the decision, rather than being report-only metrics.

**Important:** these are heuristic image-comparison metrics, not a learned garment-identity model. Resizing and pose/background changes can affect pixel metrics. Thresholds must be calibrated against labelled examples before any production policy is attached to them.

### Consent and provenance

The old ID-shape check has been removed. Consent verification now requires an explicit JSON registry match on:

- Consent ID (unique record).
- SKU scope and requested purpose.
- Granted status.
- Start and expiry timestamps with timezone information.

The per-asset provenance manifest records the verification outcome and the SHA-256 hash of the registry snapshot used. If a registry is not supplied, consent is recorded as **unverified**. The sample registry in `data/consent_registry.demo.json` contains synthetic fixtures only and is not legal evidence.

### Human release gate

Automated QA PASS does not make an asset publishable. The release node requires all three conditions:

1. QA decision is PASS.
2. Consent verification is true.
3. A human reviewer explicitly approves the asset.

The current repository provides the gate logic; a persistent authenticated review queue and CDN integration remain future work.

## Repository layout

```text
src/ecom_comfy/              Python client, batch runner, QA, consent and provenance
custom_nodes/ecom_studio_nodes/  ComfyUI V1 custom-node package
workflows/                   ComfyUI API-format image and motion workflows
data/                        Synthetic catalog, studio images and demo consent fixture
tests/                       Unit, mock-client, workflow and batch integration tests
docs/                        Architecture and workflow dependency notes
```

## Setup

Requires Python 3.12 or newer. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

### Dry run with the demo registry

```bash
ecom-comfy --dry-run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --require-consent \
  --consent-registry data/consent_registry.demo.json
```

### Full mock batch

```bash
ecom-comfy \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs \
  --mock \
  --require-consent \
  --consent-registry data/consent_registry.demo.json
```

The demo registry is appropriate only for the synthetic sample catalog. For real assets, pass a registry managed by the organization. Use `--require-consent` to stop before generation if any SKU/workflow consent check fails.

### Tests and lint

```bash
python -m pytest -q
ruff check src tests
```

## Live ComfyUI

1. Install ComfyUI and the exact third-party node packs in [workflow-dependencies.md](docs/workflow-dependencies.md).
2. Install this project's custom node package into `ComfyUI/custom_nodes/ecom_studio_nodes`.
3. Install BiRefNet-Hugo and ControlNet auxiliary nodes, IP-Adapter Plus for the lookbook, Video Helper Suite for MP4 export, and compatible checkpoint/ControlNet/upscaler weights. For the avatar lookbook, also upload the approved avatar plate and two prepared mask files listed in [workflow-dependencies.md](docs/workflow-dependencies.md).
4. Restart ComfyUI and open each workflow in the UI. Resolve any node-name/version mismatch and validate it manually.
5. Run the batch command with `--comfy-url` and an approved consent registry.

Mock-mode tests do not validate model loading, extension compatibility, GPU memory, live WebSocket behavior against every ComfyUI version, or visual quality.

## Limitations and next work

- Add a labelled garment benchmark and calibrate thresholds by product category and image style.
- Replace pixel-only garment similarity with a robust garment-region semantic/attribute evaluator.
- Add temporal metrics for motion/video, not just a representative frame.
- Add persistent approval records, authenticated reviewer identity and audit events.
- Add GPU/queue telemetry and measured throughput on a pinned deployment.
- Pin ComfyUI and all third-party custom nodes by immutable commit before deployment.
