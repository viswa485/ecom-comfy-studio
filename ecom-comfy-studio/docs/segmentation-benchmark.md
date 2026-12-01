# Fashion segmentation benchmark and integration

This feature adds a reproducible live benchmark for three **ComfyUI-RMBG** node classes, mask cleanup and optional use of the resulting masks in the main e-commerce batch pipeline.

## 1. What is compared

The repository includes three API-format ComfyUI workflows under `workflows/segmentation/`:

| Model ID | Upstream node class | Purpose |
|---|---|---|
| `birefnet` | `BiRefNetRMBG` | General foreground extraction |
| `clothes_segment` | `ClothesSegment` | SegFormer clothing parsing |
| `fashion_segment` | `FashionSegmentClothing` | SegFormer fashion/apparel parsing |

The workflows are based on the public ComfyUI-RMBG node classes. The benchmark uses the node's third output, `MASK_IMAGE`, to save a portable PNG mask. The source adapter remains external: this repository does not copy or vendor upstream model code or weights.

**Important comparison rule:** all methods must be evaluated against the same annotation definition. BiRefNet is a general foreground extractor, not a clothing-category parser. It is a fair garment-mask comparator on isolated product/flat-lay images where the garment is the foreground; it is not directly comparable to garment-only masks on photos of people unless the annotation target is the whole person/foreground.

### Comparability and cohort rules

The CLI can calculate a numeric ranking across the selected adapters, but that ranking is only scientifically interpretable when every selected adapter is evaluated on the same task definition and the same image cohort. Do not mix isolated-product foreground extraction with on-model garment parsing and present the result as a single general-purpose leaderboard. For BiRefNet, use an isolated-product/flat-lay cohort where foreground equals the annotated garment; for clothing parsers, define the exact garment classes to include and map all predictions and annotations to the same binary or class-aware target. Keep separate cohort reports for product-only, flat-lay and on-model images. The current CLI does not stratify cohorts or remap clothing taxonomies automatically; selection and annotation scope remain the benchmark operator's responsibility.

## 2. Prepare a labelled dataset

Create two directories with matching file stems:

```text
dataset/
├── images/
│   ├── SKU-0001.png
│   ├── SKU-0002.png
│   └── SKU-0003.png
└── ground-truth/
    ├── SKU-0001.png
    ├── SKU-0002.png
    └── SKU-0003.png
```

Ground-truth files must be single-channel PNG masks where garment pixels are white (255) and background pixels are black (0). Annotate the full image dimensions; do not use synthetic shapes or the model being evaluated to generate ground truth. Keep the same images and annotations for every candidate.

Recommended initial set: 30–50 representative images, then expand to cover garment categories, colors, prints, transparent fabrics, shadows, model-worn apparel and difficult backgrounds. Split the set into a development subset for tuning and a held-out test subset for final comparison. Store dataset provenance and annotation guidance alongside the dataset; do not commit customer or personal images to a public repository without permission.

## 3. Install and pin ComfyUI-RMBG

Install ComfyUI and the upstream [1038lab/ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG) custom-node pack. The workflows in this repository reference the node classes and input contracts checked against upstream source:

- `BiRefNetRMBG`
- `ClothesSegment`
- `FashionSegmentClothing`

The referenced upstream source was inspected at commit `f871167b325835b627e233d5792c93f3cfb79b18` (node definitions). Record the actual ComfyUI version, installed custom-node commit SHA and model-weight revisions in your own deployment notes. Do not blindly update custom nodes or model weights after collecting a benchmark; rerun the benchmark after any change.

ComfyUI-RMBG is GPL-3.0. Model checkpoints can have different terms from the integration node pack. Review the node-pack and each checkpoint's terms before distributing or using them commercially. This repository does not bundle upstream code or weights.

## 4. Run all three models on the same images

From `ecom-comfy-studio/`, after installing the Python package:

```bash
ecom-comfy benchmark-segmentation \
  --images-dir /path/to/dataset/images \
  --ground-truth-dir /path/to/dataset/ground-truth \
  --workflow-dir workflows/segmentation \
  --output-dir outputs/segmentation-benchmark \
  --comfy-url http://127.0.0.1:8188
```

Select a subset by repeating `--model`:

```bash
ecom-comfy benchmark-segmentation \
  --images-dir /path/to/dataset/images \
  --ground-truth-dir /path/to/dataset/ground-truth \
  --workflow-dir workflows/segmentation \
  --output-dir outputs/segmentation-benchmark \
  --model clothes_segment --model fashion_segment
```

This command uses a live ComfyUI server and intentionally has no mock option. A mock render is not a segmentation prediction and must not be used to calculate model scores.

Outputs:

```text
outputs/segmentation-benchmark/
├── segmentation-benchmark.json
├── segmentation-benchmark.csv
├── predictions/
│   ├── birefnet/
│   ├── clothes_segment/
│   └── fashion_segment/
└── comfyui-downloads/
```

The JSON contains per-image metrics, image/mask SHA-256 hashes, workflow hashes, end-to-end runtime and sampled VRAM readings. The CSV is convenient for plotting or spreadsheet analysis.

## 5. Metrics and performance interpretation

The benchmark reports:

- **IoU (Jaccard):** intersection divided by union.
- **Dice:** twice the intersection divided by the combined foreground areas.
- **Precision and recall:** foreground false-positive and false-negative behavior.
- **Boundary F1:** boundary precision/recall with a configurable pixel tolerance (default 2 px).
- **End-to-end runtime:** wall-clock time around the full client workflow, including source upload, ComfyUI queue wait, node/model execution, WebSocket/history completion handling, output download and local mask validation. This is not a measure of model-only GPU inference time.
- **Sampled VRAM delta:** difference between the pre-run device baseline and the maximum sampled device use during the run. Sampling is approximately once per second where ComfyUI responds.

VRAM is an approximate system-level observation, not PyTorch allocator peak memory; it can include other workloads and can miss short spikes. Latency includes queueing, node/model load and client/server overhead (the workflows request model unload after each run). Compare measurements only on the same hardware, ComfyUI version, model revisions and settings; do not compare this cold-load path with warm-cache throughput.

Ranking is only produced when every selected model completed successfully for every image. Primary ordering is mean IoU, then Dice, boundary F1 and median end-to-end runtime. The program's ranking is a convenience calculation, not proof that the selected adapters solve the same semantic task. Apply the cohort and taxonomy rules above before interpreting it; publish separate rankings for different image domains or annotation targets. Inspect per-image failures and qualitative overlays before selecting a production model.

### Timing semantics

The JSON and CSV field `end_to_end_seconds` measures wall-clock time around the full client call. It includes uploading the source image, queue wait, server-side model/node execution, history/WebSocket completion handling, downloading the result and local mask validation. The benchmark does not yet separate queue wait from actual GPU execution time. Treat this value as pipeline latency, not pure model inference speed.

## 6. Refine masks

The CLI provides deterministic post-processing:

```bash
ecom-comfy refine-mask \
  --input outputs/segmentation-benchmark/predictions/fashion_segment/SKU-0001.png \
  --output outputs/refined-masks/SKU-0001.png \
  --min-component-area 64 \
  --max-hole-area 64 \
  --open-kernel-size 3 \
  --close-kernel-size 5 \
  --feather-radius 0
```

Small connected foreground islands are removed, small enclosed holes are filled, optional morphology cleans edges and optional feathering produces a soft alpha edge. Tune parameters using the development split only. Keep the original raw masks and compare refined masks against held-out annotations; post-processing can erase fine straps, lace, thin heels, holes or detached accessories.

## 7. Use a selected mask in the batch QA pipeline

After choosing and validating a model, pass its mask directory into the standard batch command:

```bash
ecom-comfy run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs/fashion-batch \
  --comfy-url http://127.0.0.1:8188 \
  --require-consent \
  --consent-registry data/consent_registry.demo.json \
  --segmentation-mask-dir outputs/segmentation-benchmark/predictions/fashion_segment \
  --segmentation-model fashion_segment
```

The mask directory must contain one PNG per SKU, named `<sku_id>.png`. The QA evaluator uses that mask for garment-region comparisons instead of its fallback center/background heuristic. The QA report identifies the mask source, and the provenance manifest records the mask path, model label and SHA-256 digest. If no mask directory is supplied, the original heuristic path remains available and is labelled accordingly.

A segmentation mask is not proof of product identity or approval. Keep the separate QA, consent and human-release gates in place.

## 8. Production-readiness checklist

Before relying on this pipeline operationally:

- Pin ComfyUI, custom-node commits, model revisions, CUDA/PyTorch and runtime dependencies.
- Keep a labelled, permissioned dataset with annotation QA and a held-out test split.
- Define per-category quality thresholds; do not tune and report on the same images.
- Compare raw and refined masks for small/detached garment components.
- Establish latency and memory SLOs on the target GPU and concurrency level.
- Run a human review path for low-confidence or out-of-distribution results.
- Keep model and dataset license/provenance records and retain input/output hashes.
- Add monitoring for model-load failures, ComfyUI queue timeouts, missing outputs and quality drift.

The included tests exercise metrics, morphology and workflow contracts offline. They do not prove that the external node pack, model weights or GPU workflows load correctly in a real ComfyUI installation.
