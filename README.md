# Ecom Comfy Studio

<p align="center">
  <strong>Fashion e-commerce image workflows, orchestrated with Python and ComfyUI.</strong><br/>
  From SKU preflight to visual QA, provenance and human release review.
</p>

<p align="center">
  <a href="https://github.com/viswa485/ecom-comfy-studio/actions/workflows/ci.yml"><img alt="Python CI status" src="https://github.com/viswa485/ecom-comfy-studio/actions/workflows/ci.yml/badge.svg"/></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white"/>
  <img alt="ComfyUI" src="https://img.shields.io/badge/Workflow-ComfyUI-6B4EFF"/>
  <img alt="Project status" src="https://img.shields.io/badge/Status-Portfolio%20reference-64748B"/>
</p>

---

## The idea

A generative-media workflow is more than a prompt sent to an image model. A dependable fashion-content pipeline also needs catalog validation, predictable workflow inputs, consent checks, output inspection, traceable files and a deliberate release decision.

**Ecom Comfy Studio** is a portfolio/reference implementation exploring those engineering concerns. Python handles orchestration and evidence; ComfyUI handles the node-based media graphs.

> **Honest status:** the deterministic mock path and automated test suite are designed for offline verification. A live ComfyUI/GPU deployment and calibrated model scores are not claimed. A live benchmark runner is included, but meaningful rankings require your own manually labelled dataset and a reachable ComfyUI installation.

## At a glance

| Layer | What it demonstrates |
| --- | --- |
| Python orchestration | Async ComfyUI REST/WebSocket client, per-execution identities, unique uploads, bounded workers, history recovery and a Typer CLI |
| Workflow engineering | Three ComfyUI API-format graphs for campaign relocation, avatar lookbook and product-page motion |
| Custom ComfyUI nodes | Five V1 nodes for brand prompts, SKU validation, consent, release decisions and camera motion |
| Visual QA | Resolution, aspect ratio, masked SSIM proxy, color-histogram delta, sharpness and mask coverage; optional externally benchmarked garment masks |
| Governance | Fail-closed registry verification scoped by consent ID, SKU, purpose, status and validity window |
| Segmentation | Live comparison of BiRefNet, Clothes Segment and Fashion Segment with IoU, Dice, precision, recall, boundary F1, latency and sampled VRAM |
| Traceability | SHA-256 hashes plus the exact patched workflow snapshot and reported ComfyUI version |
| Release discipline | QA PASS is not publish approval; a separate human approval signal is required |

## How the pipeline fits together

![Ecom Comfy Studio pipeline overview](ecom-comfy-studio/docs/screenshots/pipeline-overview.svg)

1. **Preflight** — parse the sample catalog, check source images and load workflow JSON.
2. **Consent** — when enabled, verify every SKU/workflow pair against an explicit registry.
3. **Execute** — upload the source image, patch the workflow and run the async ComfyUI client.
4. **Inspect** — evaluate the generated image or a representative video frame; retry eligible results.
5. **Record** — write a QA JSON report and a provenance manifest for each output.
6. **Review** — keep the release gate blocked until a human approval signal is supplied.

## The three workflows

| Workflow | Purpose | Important detail |
| --- | --- | --- |
| `01_campaign_relocation.json` | Re-stage a studio garment image in an editorial campaign scene | BiRefNet foreground mask, Canny/ControlNet structure guidance, inpainting and upscaling |
| `02_digital_avatar_lookbook.json` | Compose a lookbook around a separately supplied avatar pose plate | SDXL IP-Adapter Plus, OpenPose ControlNet and prepared masks |
| `03_motion_from_stills.json` | Create a product-page motion clip from a hero still | Deterministic pan/zoom frames from `EcomCameraMotion`, exported by Video Helper Suite |

The third graph is **camera-motion animation, not generative video synthesis**. In live ComfyUI mode, the graph is configured to export H.264 MP4. The offline mock client writes a small animated WebP so the Python pipeline can exercise its video/animation QA path without a GPU.

## Fashion segmentation and benchmark

The project now includes three live ComfyUI API workflows based on the upstream [1038lab/ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG) node classes: `BiRefNetRMBG`, `ClothesSegment` and `FashionSegmentClothing`. The upstream node pack is installed separately; its source and weights are not copied into this repository.

The benchmark requires the same images and manually annotated garment masks for each model. It reports IoU, Dice, precision, recall and boundary F1, plus wall-clock inference latency and approximate sampled VRAM usage. It withholds an overall ranking if any selected model fails on any sample. BiRefNet is a foreground extractor, so compare it to garment-only masks only on isolated product images where the garment is the foreground.

See [the full benchmark and dataset guide](ecom-comfy-studio/docs/segmentation-benchmark.md). Example:

```bash
ecom-comfy benchmark-segmentation \
  --images-dir /path/to/dataset/images \
  --ground-truth-dir /path/to/dataset/ground-truth \
  --workflow-dir workflows/segmentation \
  --output-dir outputs/segmentation-benchmark \
  --comfy-url http://127.0.0.1:8188
```

Refine a predicted mask with connected-component cleanup, small-hole filling and optional edge feathering:

```bash
ecom-comfy refine-mask \
  --input outputs/segmentation-benchmark/predictions/fashion_segment/SKU-0001.png \
  --output outputs/refined-masks/SKU-0001.png
```

Then use those masks in the regular batch QA pipeline. The QA report records the mask path/source; the provenance manifest records the chosen model label and mask SHA-256:

```bash
ecom-comfy run --csv data/catalog_sample.csv \
  --workflows-dir workflows --output-dir outputs/masked-batch --mock \
  --segmentation-mask-dir outputs/refined-masks \
  --segmentation-model fashion_segment
```

No benchmark scores are published in this repository because it does not include a labelled fashion dataset. Do not treat synthetic masks, mock mode or inferred masks as ground truth.

## Custom node pack

The `custom_nodes/ecom_studio_nodes` package contains five ComfyUI V1 nodes:

- **EcomBrandPrompt** — composes an inspectable prompt from a brand profile and campaign brief.
- **EcomSKUValidator** — checks the SKU and required campaign metadata.
- **EcomConsentRegistryGate** — checks consent scope and validity from registry JSON.
- **EcomAssetReleaseGate** — requires QA PASS, verified consent and a human approval signal.
- **EcomCameraMotion** — generates deterministic pan/zoom frame sequences from an image.

The release node is a graph-level guardrail, not an access-control system. A real deployment must verify approvals in trusted orchestration or an authenticated review service.

## Quick start

Requires Python 3.12 or newer. From the repository root:

```bash
cd ecom-comfy-studio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 1. Validate inputs without generating assets

```bash
ecom-comfy run --dry-run --csv data/catalog_sample.csv --workflows-dir workflows --require-consent --consent-registry data/consent_registry.demo.json
```

### 2. Run the deterministic offline demo

```bash
ecom-comfy run --csv data/catalog_sample.csv --workflows-dir workflows --output-dir outputs/demo --mock --require-consent --consent-registry data/consent_registry.demo.json --lighting golden_hour --seed 42
```

This exercises batch orchestration, mock asset creation, QA reports and provenance manifests. It does **not** call a diffusion model or a live ComfyUI server. The sample consent registry is synthetic test data only and is not legal evidence.

### 3. Run tests and lint

```bash
python -m pytest -q
ruff check src tests
```

## Outputs

The batch runner writes one folder per SKU and workflow, plus a batch-level summary:

```text
outputs/
├── batch_summary.json
└── SKU-0001/
    └── 01_campaign_relocation/
        ├── SKU-0001_01_campaign_relocation_00001.png
        ├── SKU-0001_01_campaign_relocation_00001.qa.json
        └── SKU-0001_01_campaign_relocation_00001.provenance.json
```

Each asset record includes its QA decision, attempts, timing and consent verification status. The summary records job totals, failures, QA decision counts and aggregate runtime/throughput measurements from that run.

## Live ComfyUI execution

The JSON graphs reference ComfyUI core nodes, third-party node packs and the repository's custom nodes. Review [the dependency and input-file guide](ecom-comfy-studio/docs/workflow-dependencies.md), install compatible model files, copy the custom node package into your ComfyUI installation and open each graph in the ComfyUI UI before running it.

Then run the batch client against your local server, using an organization-managed registry:

```bash
ecom-comfy run --csv data/catalog_sample.csv --workflows-dir workflows --output-dir outputs/live --comfy-url http://127.0.0.1:8188 --require-consent --consent-registry /path/to/approved-consent-registry.json
```

Mock-mode tests do not verify third-party node compatibility, model loading, GPU memory, live WebSocket behavior or generated-image quality.

## Screenshots and CI

The [GitHub Actions workflow](https://github.com/viswa485/ecom-comfy-studio/actions/workflows/ci.yml) runs tests, lint, input preflight and the deterministic mock batch. Each successful run uploads an **Ecom Comfy Studio demo screenshot** as a downloadable workflow artifact.

The screenshot is generated from the actual batch summary produced by that CI run; it is not a fabricated benchmark or a live ComfyUI/GPU capture.

## Engineering boundaries

- Pixel SSIM and HSV histogram distance are comparison proxies, not semantic proof of garment identity.
- Automated pixel QA is restricted to campaign relocation with a supplied validated garment mask; heuristic masks, avatar images and motion/video require human review until dedicated validators and labelled test sets exist.
- The demo consent registry contains synthetic records only.
- A SHA-256 digest identifies exact bytes; it does not establish that an underlying consent record is legally sufficient.
- A graph-level Boolean approval input is not a secure production approval mechanism.
- The motion workflow creates deterministic camera movement; it does not generate new video content.
- Third-party node packs and model files must be version-pinned and license-checked by the deployment owner.

## Project map

- [Application implementation and commands](ecom-comfy-studio/README.md)
- [Architecture and trust boundaries](ecom-comfy-studio/docs/architecture.md)
- [Workflow dependencies and required external inputs](ecom-comfy-studio/docs/workflow-dependencies.md)
- [Fashion segmentation benchmark and dataset guide](ecom-comfy-studio/docs/segmentation-benchmark.md)
- [Workflow graph notes](ecom-comfy-studio/workflows/README.md)
- [Custom node installation](ecom-comfy-studio/custom_nodes/README.md)
- [Sample catalog](ecom-comfy-studio/data/catalog_sample.csv)
- [Synthetic demo consent registry](ecom-comfy-studio/data/consent_registry.demo.json)
- [Contribution guidelines](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [MIT license](ecom-comfy-studio/LICENSE)

---

<p align="center">
  <sub>Built as an engineering portfolio project — designed to make the workflow, its evidence and its limitations inspectable.</sub>
</p>
