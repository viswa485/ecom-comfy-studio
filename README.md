# Ecom Comfy Studio

<p align="center">
  <strong>Fashion e-commerce image workflows, orchestrated with Python and ComfyUI.</strong><br/>
  From SKU preflight and DAG validation to visual QA, provenance, and signed human release review.
</p>

<p align="center">
  <a href="https://github.com/viswa485/ecom-comfy-studio/actions/workflows/ci.yml"><img alt="Python CI status" src="https://github.com/viswa485/ecom-comfy-studio/actions/workflows/ci.yml/badge.svg"/></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white"/>
  <img alt="ComfyUI" src="https://img.shields.io/badge/Workflow-ComfyUI-6B4EFF"/>
  <img alt="Project status" src="https://img.shields.io/badge/Status-Portfolio%20reference-64748B"/>
</p>

---

## Overview

A generative-media workflow is more than a prompt sent to an image model. A dependable fashion-content pipeline also needs catalog validation, graph preflight, consent verification, output inspection, traceable files, an HTML visual review view, and an explicit release decision.

**Ecom Comfy Studio** is a portfolio/reference implementation exploring those engineering concerns. Python handles orchestration, validation, and audit evidence; ComfyUI handles node-based media graphs.

> **Honest status:** the deterministic `--mock` path and automated test suite are designed for offline verification. A live ComfyUI/GPU deployment and calibrated model scores are not claimed. A live segmentation benchmark runner is included, but meaningful rankings require your own manually labelled dataset and a reachable ComfyUI installation.

## At a glance

| Layer | What it demonstrates |
| --- | --- |
| Python orchestration | Async ComfyUI REST/WebSocket client, per-execution client IDs, unique uploads, `/object_info` node preflight, DAG link/cycle validation, bounded worker queue, and a Typer CLI |
| Workflow engineering | Three ComfyUI API-format graphs for campaign relocation, avatar lookbook, and deterministic product-page motion |
| Custom ComfyUI nodes | Five V1 nodes for brand prompts, SKU validation, consent gating, release gating, and camera motion |
| Visual QA | Resolution, aspect ratio, masked SSIM proxy, HSV color-histogram delta, Laplacian sharpness ratio, and mask coverage; conservative `HUMAN_REVIEW` fallback unless validated masks are supplied |
| Governance | Fail-closed consent registry verification scoped by consent ID, SKU, purpose, status, and timezone-aware validity window |
| Segmentation | Live comparison of BiRefNet, Clothes Segment, and Fashion Segment with IoU, Dice, precision, recall, boundary F1, end-to-end runtime, and sampled VRAM |
| Traceability | SHA-256 hashes (source, output, workflow, consent registry snapshot, masks, auxiliary inputs), patched workflow snapshot, and reported ComfyUI version |
| Release discipline | QA `PASS` is not publish approval; supports HMAC-signed reviewer decisions bound to immutable provenance evidence plus a static offline HTML review gallery |

## Architecture

![Ecom Comfy Studio pipeline overview](docs/screenshots/pipeline-overview.svg)

```text
Catalog CSV + Studio Images
         |
         v
  Preflight (CSV schema, image integrity, workflow DAG, /object_info in live mode)
         |
         v
  Consent Gate (--require-consent -> fail-closed registry scope & window check)
         |
         v
  Async ComfyUI Client (unique uploads, WS-before-POST, history fallback, or --mock)
         |
         v
  Visual QA Gate + Bounded Retry (masked SSIM, HSV delta, sharpness, mask coverage)
         |
         v
  Evidence (QA JSON + SHA-256 Provenance JSON + optional static HTML review gallery)
         |
         v
  Human Review Gate (ecom-comfy review-asset / verify-approval)
```

See [docs/architecture.md](docs/architecture.md) for failure behavior and trust boundaries.

## The three workflows

| Workflow | Purpose | Important detail |
| --- | --- | --- |
| `01_campaign_relocation.json` | Re-stage a studio garment image in an editorial campaign scene | BiRefNet foreground mask, Canny/ControlNet structure guidance, background inpainting, source garment composite, and 4x upscaling |
| `02_digital_avatar_lookbook.json` | Compose a lookbook around a separately supplied avatar pose plate | SDXL IP-Adapter Plus (`IPAdapterModelLoader` + `CLIPVisionLoader`), OpenPose ControlNet, and prepared avatar try-on mask |
| `03_motion_from_stills.json` | Create a product-page motion clip from a hero still | Deterministic pan/zoom frames from `EcomCameraMotion`, exported by Video Helper Suite (`VHS_VideoCombine`) |

The third graph is **deterministic camera-motion animation, not generative video synthesis**. In live ComfyUI mode, it exports H.264 MP4; the offline mock client writes a small animated WebP so the Python pipeline exercises its animated/video QA path without a GPU.

## Fashion segmentation benchmark

Three live ComfyUI API workflows under `workflows/segmentation/` integrate the upstream [1038lab/ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG) node classes: `BiRefNetRMBG`, `ClothesSegment`, and `FashionSegmentClothing`. The upstream pack is installed separately; its code and weights are not bundled.

The benchmark requires the same images and manually annotated garment masks for every model. It reports IoU, Dice, precision, recall, and boundary F1, plus end-to-end runtime and approximate sampled VRAM usage, and withholds an overall ranking if any model fails on any sample.

See [docs/segmentation-benchmark.md](docs/segmentation-benchmark.md). Example:

```bash
ecom-comfy benchmark-segmentation \
  --images-dir /path/to/dataset/images \
  --ground-truth-dir /path/to/dataset/ground-truth \
  --workflow-dir workflows/segmentation \
  --output-dir outputs/segmentation-benchmark \
  --comfy-url http://127.0.0.1:8188
```

Refine a predicted mask and pass validated masks into the batch QA pipeline:

```bash
ecom-comfy refine-mask \
  --input outputs/segmentation-benchmark/predictions/fashion_segment/SKU-0001.png \
  --output outputs/refined-masks/SKU-0001.png

ecom-comfy run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs/masked-batch \
  --mock \
  --segmentation-mask-dir outputs/refined-masks \
  --segmentation-model fashion_segment
```

No benchmark scores are published in this repository because it does not include a labelled fashion dataset.

## Custom node pack

`custom_nodes/ecom_studio_nodes` implements five ComfyUI V1 nodes:

- **EcomBrandPrompt** — composes an inspectable prompt from a brand profile and campaign brief.
- **EcomSKUValidator** — validates safe SKU identifiers and required campaign metadata.
- **EcomConsentRegistryGate** — checks consent scope and validity from registry JSON.
- **EcomAssetReleaseGate** — requires QA `PASS`, verified consent, and a human approval signal.
- **EcomCameraMotion** — generates deterministic pan/zoom frame sequences with bicubic interpolation and `[0, 1]` float clamping.

See [custom_nodes/README.md](custom_nodes/README.md) for installation and trust boundaries.

## Setup

Requires Python 3.12 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
```

## Quick start

### 1. Validate inputs without generating assets

```bash
ecom-comfy run --dry-run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --require-consent \
  --consent-registry data/consent_registry.demo.json
```

### 2. Run the deterministic offline demo and generate the HTML review report

```bash
ecom-comfy run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs/demo \
  --mock \
  --require-consent \
  --consent-registry data/consent_registry.demo.json \
  --lighting golden_hour \
  --seed 42 \
  --html-report outputs/demo/batch_report.html
```

You can also generate the static HTML gallery from any existing `batch_summary.json`:

```bash
ecom-comfy report --summary outputs/demo/batch_summary.json
```

Or use the included `Makefile` shortcuts (`make dry-run`, `make run-mock`, `make test`, `make lint`, `make typecheck`, `make format-check`).

### 3. Record and verify signed human review

```bash
export ECOM_REVIEWER_KEYS_JSON='{"creative-lead":"<unique-random-secret-at-least-32-bytes>"}'

ecom-comfy review-asset \
  --manifest outputs/demo/SKU-TRENCH-001/01_campaign_relocation/SKU-TRENCH-001_01_campaign_relocation_00001.provenance.json \
  --reviewer-id creative-lead \
  --decision approve \
  --reason "Reviewed garment fidelity, composition and campaign brief"

ecom-comfy verify-approval \
  --manifest outputs/demo/SKU-TRENCH-001/01_campaign_relocation/SKU-TRENCH-001_01_campaign_relocation_00001.provenance.json \
  --reviewer-id creative-lead
```

### 4. Run tests, lint, formatting, and type checks

```bash
python -m pytest -q
ruff check src tests custom_nodes scripts
ruff format --check src tests custom_nodes scripts
mypy
```

## Outputs

```text
outputs/demo/
├── batch_summary.json
├── batch_report.html                     # optional static offline visual QA gallery
└── SKU-TRENCH-001/
    └── 01_campaign_relocation/
        ├── SKU-TRENCH-001_01_campaign_relocation_00001.png
        ├── SKU-TRENCH-001_01_campaign_relocation_00001.qa.json
        └── SKU-TRENCH-001_01_campaign_relocation_00001.provenance.json
```

## Live ComfyUI execution

Review [docs/workflow-dependencies.md](docs/workflow-dependencies.md), install compatible model weights and third-party node packs, copy `custom_nodes/ecom_studio_nodes` into `$COMFYUI_ROOT/custom_nodes/`, and validate each graph in the ComfyUI UI before running:

```bash
ecom-comfy run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs/live \
  --comfy-url http://127.0.0.1:8188 \
  --workflow-inputs-dir workflow-inputs \
  --require-consent \
  --consent-registry /path/to/approved-consent-registry.json
```

Mock-mode tests do not verify third-party node compatibility, model loading, GPU memory, live WebSocket behavior against every ComfyUI version, or generated-image quality.

## Engineering boundaries and limitations

- Pixel SSIM and HSV histogram distance are comparison proxies, not semantic proof of garment identity.
- Automated pixel QA is restricted to `01_campaign_relocation` with a supplied, validated garment mask; heuristic masks, avatar lookbooks, and motion clips require `HUMAN_REVIEW`.
- `01_campaign_relocation.json` composites the original studio garment pixels back into the generated scene; full garment relighting (such as IC-Light) is not wired into the default graph.
- The demo consent registry contains synthetic records only and is not legal evidence.
- Signed review records bind decisions to output hashes via HMAC-SHA256, but do not replace an enterprise IdP, SSO/MFA, or immutable audit service.
- Third-party node packs and model checkpoints must be version-pinned and license-checked by the deployment owner.

## Project map

- [Architecture and trust boundaries](docs/architecture.md)
- [Workflow dependencies and required external inputs](docs/workflow-dependencies.md)
- [Fashion segmentation benchmark guide](docs/segmentation-benchmark.md)
- [Workflow graph notes](workflows/README.md)
- [Custom node documentation](custom_nodes/README.md)
- [Sample catalog](data/catalog_sample.csv)
- [Synthetic demo consent registry](data/consent_registry.demo.json)
- [Contribution guidelines](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [MIT license](LICENSE)
