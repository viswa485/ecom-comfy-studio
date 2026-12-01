# Ecom Comfy Studio — Application

Python orchestration and ComfyUI API-format workflows for fashion e-commerce image generation and deterministic product-page motion.

> **Status:** portfolio/reference implementation. Offline mock execution and the automated tests exercise the Python pipeline. Live ComfyUI, GPU performance and model-specific image quality are not verified here.

## Architecture

The CLI treats ComfyUI as an execution service behind a Python control layer:

```text
Catalog CSV + source images
          |
          v
   Catalog / workflow preflight
          |
          v
  Optional registry consent gate
          |
          v
  Async ComfyUI client (REST + WS)
          |
          v
  Image / animated asset output
          |
          v
   Visual QA + bounded retry
          |
          v
  QA report + SHA-256 provenance
          |
          v
       Human review
```

See [the architecture notes](docs/architecture.md) for failure behavior and trust boundaries.

## Capabilities

### Python client and batch orchestration

- Async ComfyUI REST and WebSocket execution client with per-execution client IDs, unique uploaded input names, history-based completion recovery, progress handling and timeouts. Safe/idempotent HTTP operations are retried; generation submission is not automatically retried, to avoid duplicate jobs after an ambiguous network failure.
- Retry handling for safe/idempotent transient HTTP operations; generation submission is not automatically retried after ambiguous failures, to avoid duplicate prompt jobs.
- Parameterized workflow templates, repeatable seeds and filename prefixes.
- Fixed-size SKU × workflow worker pool, per-job error isolation and configurable QA retries.
- Deterministic `--mock` mode for offline execution without ComfyUI or a GPU.
- Per-job and aggregate duration/throughput fields in the batch summary.

### Workflow graphs

| File | Output intent | Main building blocks |
| --- | --- | --- |
| `01_campaign_relocation.json` | Editorial campaign still | BiRefNet segmentation, Canny/ControlNet, background inpainting, compositing and upscale |
| `02_digital_avatar_lookbook.json` | Avatar lookbook still | SDXL IP-Adapter Plus, OpenPose ControlNet and prepared avatar/garment masks |
| `03_motion_from_stills.json` | Product-page motion clip | `EcomCameraMotion` pan/zoom frames and `VHS_VideoCombine` H.264 MP4 export |

The motion graph is **deterministic camera animation, not generative video**. The live ComfyUI graph exports MP4; the mock client emits an animated WebP to exercise the offline QA path.

### Custom nodes

The package in `custom_nodes/ecom_studio_nodes` implements five ComfyUI V1 nodes:

- `EcomBrandPrompt` — combines brand tone, color direction and product constraints with the campaign brief.
- `EcomSKUValidator` — validates a safe SKU and required campaign fields.
- `EcomConsentRegistryGate` — checks consent ID, SKU, purpose, status and validity against registry JSON.
- `EcomAssetReleaseGate` — requires QA PASS, verified consent and human approval.
- `EcomCameraMotion` — creates a deterministic pan/zoom frame sequence with OpenCV.

The brand-prompt node is integrated into the two still-image graphs. The motion graph does not use a diffusion prompt node.

### Visual QA

The QA report includes:

- Garment-region masked SSIM proxy.
- HSV histogram distance as a color-drift proxy.
- Output resolution and aspect-ratio delta.
- Laplacian-variance sharpness ratio.
- Garment-mask coverage as a basic segmentation reliability indicator.

Verdicts are `PASS`, `RETRY` or `HUMAN_REVIEW`. Only campaign relocation with a supplied, validated garment mask is eligible for an automated pixel-metric verdict. A heuristic fallback mask can never authorize PASS, and avatar/motion workflows stay in HUMAN_REVIEW until workflow-specific semantic/temporal validators are implemented. The motion QA path currently samples one representative frame. These are heuristic image-comparison metrics, not a trained garment-identity model.

### Fashion segmentation benchmark

Three workflow adapters integrate the upstream ComfyUI-RMBG classes `BiRefNetRMBG`, `ClothesSegment` and `FashionSegmentClothing`. Run `ecom-comfy benchmark-segmentation --help` for options. The benchmark uses manually annotated masks and reports IoU, Dice, precision, recall, boundary F1, end-to-end runtime and sampled VRAM. It deliberately does not support mock scoring.

The `ecom-comfy refine-mask` command removes small foreground islands, fills small enclosed holes and optionally applies morphology/edge feathering. To use a labelled output mask during a normal batch run, pass `--segmentation-mask-dir` and `--segmentation-model` to `ecom-comfy run`. The mask directory must contain a non-empty PNG named `<sku_id>.png` for each SKU. QA and provenance reports retain mask source, model label and SHA-256 hash.

Read [the benchmark guide](docs/segmentation-benchmark.md) before running comparisons. No result is meaningful without consistent manual annotations and a held-out test set.

### Consent and provenance

When `--require-consent` is enabled, the runner fails before generation unless each SKU/workflow pair has a valid registry record scoped by consent ID, SKU, purpose, status and timezone-aware validity window.

Each asset gets a QA JSON report and provenance JSON manifest, including SHA-256 hashes for the source, output, workflow and supplied registry snapshot, plus the exact patched workflow snapshot, the ComfyUI version reported by the server, and each supplied auxiliary workflow input's source path, ComfyUI filename and SHA-256 digest. The included `data/consent_registry.demo.json` is synthetic fixture data only; it is not legal evidence.

### Human release gate

Automated QA PASS does not make an asset publishable. The graph-level release node requires QA PASS, verified consent and a human approval input. The CLI also supports a signed review record bound to the exact output bytes and provenance evidence:

```bash
# Configure this JSON map through a secret manager; each reviewer id must have a unique
# random secret of at least 32 bytes. Never commit the value to the repository.
export ECOM_REVIEWER_KEYS_JSON='{"creative-lead":"<unique-random-secret-at-least-32-bytes>"}'

ecom-comfy review-asset \
  --manifest outputs/SKU-0001/01_campaign_relocation/asset.provenance.json \
  --reviewer-id creative-lead \
  --decision approve \
  --reason "Reviewed garment fidelity, composition and campaign brief"

ecom-comfy verify-approval \
  --manifest outputs/SKU-0001/01_campaign_relocation/asset.provenance.json \
  --reviewer-id creative-lead
```

Approval requires a PASS QA verdict and verified consent. Verification fails if the output file or signed provenance evidence changes. Reviewer IDs are mapped to unique HMAC secrets; the CLI does not authenticate a person, manage credentials, provide SSO/MFA, or replace a managed identity provider. Secrets must be provisioned and rotated outside this repository. A hosted review queue and publication/CDN integration remain deployment work.

## Setup

Requires Python 3.12 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run modes

### Validate only

```bash
ecom-comfy run --dry-run --csv data/catalog_sample.csv --workflows-dir workflows --require-consent --consent-registry data/consent_registry.demo.json
```

### Deterministic mock batch

```bash
ecom-comfy run --csv data/catalog_sample.csv --workflows-dir workflows --output-dir outputs/demo --mock --require-consent --consent-registry data/consent_registry.demo.json --lighting golden_hour --seed 42
```

Mock mode creates deterministic synthetic assets from the source image. It exercises orchestration, QA, consent and provenance code; it does not run a diffusion model.

### Test suite and lint

```bash
python -m pytest -q
ruff check src tests
```

## Live ComfyUI

1. Install ComfyUI and the compatible third-party packs listed in [workflow-dependencies.md](docs/workflow-dependencies.md).
2. Copy `custom_nodes/ecom_studio_nodes` into `ComfyUI/custom_nodes/`.
3. Install model files and prepare the separate avatar/mask images listed in the dependency guide.
4. For per-SKU auxiliary images such as avatar pose plates and try-on masks, arrange files as `workflow-inputs/<SKU>/<workflow-stem>/<filename>` and pass `--workflow-inputs-dir workflow-inputs`. Preflight validates each referenced image and the client uploads it under an execution-unique filename.
5. Restart ComfyUI and open each graph in the UI. Resolve any node-name/version mismatch and validate it manually.
6. Run the CLI with `--comfy-url http://127.0.0.1:8188` and an organization-managed consent registry.

Mock-mode tests do not validate model loading, extension compatibility, GPU memory, live WebSocket behavior against every ComfyUI version or visual quality.

## Output structure

```text
outputs/
├── batch_summary.json
└── SKU-0001/
    └── 01_campaign_relocation/
        ├── *.png
        ├── *.qa.json
        └── *.provenance.json
```

## Limitations and next work

- Build and hold out a labelled garment-fidelity benchmark before enabling wider automatic QA.
- Add semantic garment-region and attribute evaluation for avatar composition.
- Add temporal consistency metrics for motion/video; until then those workflows stay in HUMAN_REVIEW.
- Add a deployment lockfile containing immutable ComfyUI/node-pack revisions and model-weight hashes.
- Move release approval into an authenticated review service with immutable audit events.
- Measure GPU utilization, queue latency, workflow runtimes and retry rates on pinned hardware.
- Pin ComfyUI and third-party node packs by immutable commit before deployment.
