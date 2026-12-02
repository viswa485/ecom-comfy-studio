# Workflow dependencies and external inputs

This guide reflects the node classes and model filenames referenced by the JSON graphs in this repository. It is a **compatibility checklist**, not a lockfile: the exact ComfyUI/node-pack versions have not been smoke-tested together in a live installation.

## Repository custom nodes

Copy `custom_nodes/ecom_studio_nodes` into `ComfyUI/custom_nodes/`, restart ComfyUI and confirm all five nodes load:

- `EcomBrandPrompt`
- `EcomSKUValidator`
- `EcomConsentRegistryGate`
- `EcomAssetReleaseGate`
- `EcomCameraMotion`

The two still-image graphs use `EcomBrandPrompt`; the motion graph uses `EcomCameraMotion`. The Python runner independently performs registry checks and writes QA/provenance evidence.

## Third-party node packs

| Pack | Use | Validation note |
| --- | --- | --- |
| [ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG) | Campaign relocation plus three segmentation benchmark workflows | Upstream node classes checked against commit `f871167b325835b627e233d5792c93f3cfb79b18`: `BiRefNetRMBG`, `ClothesSegment`, `FashionSegmentClothing`. Install the pack separately; do not copy it into this repository. Integration license is GPL-3.0; check each checkpoint's own terms. |


| Referenced class type | Workflow | Candidate pack / note |
| --- | --- | --- |
| `BiRefNetRMBG` | Campaign relocation + benchmark | Upstream-verified node class and input contract from ComfyUI-RMBG; outputs the garment/foreground mask used by downstream nodes |
| `CannyEdgePreprocessor`, `OpenposePreprocessor` | Campaign, avatar | [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) |
| `IPAdapterModelLoader`, `IPAdapterAdvanced` | Avatar lookbook | [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) — maintenance-only upstream; pin a known working commit or replace this dependency before relying on the avatar graph; paired with core `CLIPVisionLoader` |
| `VHS_VideoCombine` | Motion from stills | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) |

Other graph classes are expected to come from ComfyUI core. Verify the exact node list in the target installation; node names and input schemas can change across releases.

## Model files referenced by the graphs

| Model file / identifier | Workflow | Typical ComfyUI model family |
| --- | --- | --- |
| `juggernautXL_v9Rundiffusionphoto2.safetensors` | Campaign relocation | SDXL checkpoint |
| `sd_xl_base_1.0.safetensors` | Avatar lookbook | SDXL base checkpoint |
| `controlnet-canny-sdxl-1.0.safetensors` | Campaign relocation | SDXL Canny ControlNet |
| `controlnet-openpose-sdxl-1.0.safetensors` | Avatar lookbook | SDXL OpenPose ControlNet |
| `ip-adapter-plus_sdxl_vit-h.safetensors` | Avatar lookbook | SDXL IP-Adapter Plus |
| `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | Avatar lookbook | CLIP Vision encoder (`CLIPVisionLoader`) |
| `4x-UltraSharp.pth` | Campaign and avatar | Upscale model |
| `1038lab/BiRefNet` (`BiRefNet-general`) | Campaign relocation + benchmark | BiRefNet model repository used by the upstream `BiRefNetRMBG` adapter |
| `1038lab/segformer_clothes` | Segmentation benchmark | SegFormer clothing parser loaded by `ClothesSegment` |
| `1038lab/segformer_fashion` | Segmentation benchmark | SegFormer fashion parser loaded by `FashionSegmentClothing` |

These weights are not bundled. Place each file in the folder expected by its node pack, verify its source/license and record its SHA-256 hash in the deployment model manifest.

## Additional lookbook inputs

The avatar graph expects these two files to be available in the ComfyUI input directory:

- `consented_avatar_base.png` — an approved avatar pose plate with documented permission scope.
- `avatar_tryon_mask.png` — prepared target-region mask for the avatar inpaint area.

These files are not included. To upload them automatically per catalog SKU, arrange them under:
```text
workflow-inputs/
└── SKU-0001/
    └── 02_digital_avatar_lookbook/
        ├── consented_avatar_base.png
        └── avatar_tryon_mask.png
```
Then pass `--workflow-inputs-dir workflow-inputs` to `ecom-comfy run` (or use the same argument with `--dry-run`). Preflight checks each required auxiliary image and the client uploads it using an execution-unique remote name. Without this option, the files must already exist in ComfyUI's input directory. Preview mask polarity in the ComfyUI UI before generation; invert masks if the selected inpaint region is reversed. The synthetic consent fixture in this repository is not permission to use any real person's likeness.

## What differs in mock mode

The `--mock` path does not load any of the third-party packs or model weights. It generates deterministic synthetic assets from the input image to exercise Python orchestration, QA, consent checks and provenance writing. It is not a substitute for validating the live ComfyUI graphs.

For motion specifically, the live graph uses `EcomCameraMotion` followed by `VHS_VideoCombine` to export MP4. The offline mock client emits animated WebP output.

## Recommended live validation order

The new benchmark workflows are deliberately isolated in `workflows/segmentation/`; they do not silently change the legacy campaign or avatar graphs. Confirm the three segmentation node classes load before starting any comparative run.


1. Start ComfyUI and inspect custom-node import logs.
2. Confirm `EcomBrandPrompt` and `EcomCameraMotion` appear in the **Ecom Studio** category.
3. Validate `01_campaign_relocation.json` and the BiRefNet class/model.
4. Validate `02_digital_avatar_lookbook.json` using `--workflow-inputs-dir` or with both auxiliary avatar files preloaded in ComfyUI's input directory.
5. Validate `03_motion_from_stills.json`, including frame count and MP4 export.
6. Run one SKU per workflow before increasing concurrency.
7. Record ComfyUI version, node-pack commit SHAs, model hashes, settings and QA output. The provenance manifest records the ComfyUI version and exact patched workflow graph, but upstream node/model revisions still require a deployment lockfile.
