# ComfyUI workflow graphs

The JSON files in this directory use ComfyUI API format: each node has a `class_type` and an `inputs` object. The Python client loads, patches and submits these graphs.

## Workflow summary

| File | Graph shape | Output |
| --- | --- | --- |
| `01_campaign_relocation.json` | Load studio image → BiRefNet mask → Canny/ControlNet-guided inpainting → composite and upscale | Campaign still |
| `02_digital_avatar_lookbook.json` | Load garment + avatar + masks → IP-Adapter + OpenPose ControlNet → inpaint and upscale | Lookbook still |
| `03_motion_from_stills.json` | Load hero still → EcomCameraMotion → Video Helper Suite | H.264 MP4 in live ComfyUI mode |

## Dynamic input contract

The Python patcher uses the `_meta.ecom_param` field to find parameters. It only updates nodes explicitly tagged for the relevant input.

| Tag | Node input | Behavior |
| --- | --- | --- |
| `input_image` | `inputs.image` | Replaced with the uploaded catalog image name |
| `brand_prompt` | `inputs.campaign_brief` | Campaign brief and selected lighting description are inserted into the repository custom node |
| `prompt` | `inputs.text` | A linked positive prompt is preserved; a plain text template can be rendered |
| `negative_prompt` | `inputs.text` | Optional negative-prompt override |
| `seed` | `inputs.seed` / `inputs.noise_seed` | Replaced with the deterministic seed |
| `output_asset` | `inputs.filename_prefix` | Set to the SKU/workflow output prefix |

A node-link pair such as `["18", 0]` must remain a ComfyUI link. Replacing it with a string would break the graph.

## 1. Campaign relocation

`01_campaign_relocation.json` uses the uploaded studio still as the source, estimates a foreground mask with the upstream `BiRefNetRMBG` node from ComfyUI-RMBG (model `BiRefNet-general`), and uses Canny edges with ControlNet to guide the inpainted scene. The original source is composited back through the garment mask before upscaling, reducing the risk of changing the product region.

The graph contains an `EcomBrandPrompt` node (ID `18`) connected to the positive `CLIPTextEncode` node (ID `5`). The Python patcher updates the tagged input image, brand brief, seed and output prefix.

## 2. Digital avatar lookbook

`02_digital_avatar_lookbook.json` takes three image inputs:

- Node `2`: uploaded catalog garment reference (patched by the Python client via `_meta.ecom_param = "input_image"`).
- Node `3`: `consented_avatar_base.png` pose plate.
- Node `5`: `avatar_tryon_mask.png` target-region mask for the avatar inpaint area.

The graph loads SDXL IP-Adapter Plus (`IPAdapterModelLoader` node `20` and `CLIPVisionLoader` node `21`) for garment reference conditioning and OpenPose ControlNet for the approved avatar pose. It then samples an inpainted composition and upscales the still.

The graph contains an `EcomBrandPrompt` node (ID `19`) connected to the positive `CLIPTextEncode` node (ID `6`). The two auxiliary avatar/mask files are external inputs and are not included in the repository; pass `--workflow-inputs-dir` to upload them per SKU, or preload them in ComfyUI's input directory. Use only a pose plate with a documented permission scope.

## 3. Motion from stills

`03_motion_from_stills.json` is intentionally simple:

```mermaid
flowchart LR
    A["LoadImage"] --> B["EcomCameraMotion<br/>48 frames, eased pan + zoom"]
    B --> C["VHS_VideoCombine<br/>H.264 MP4"]
```

This is **deterministic camera movement** applied to a still. It is not a latent video model, frame interpolation or generative motion synthesis. The separate mock client writes animated WebP assets for offline pipeline testing; live ComfyUI uses the configured Video Helper Suite MP4 export node.

## Validation checklist

1. Run `ecom-comfy run --dry-run` with the sample catalog and demo consent registry.
2. Start a pinned ComfyUI version with all required custom nodes installed.
3. Open each workflow in the UI and resolve any missing or renamed node class.
4. Validate the campaign graph with a test garment and inspect mask boundaries.
5. Validate the avatar graph with the approved pose plate and both prepared masks.
6. Validate the motion graph and inspect its exported frame rate, duration and MP4 encoding.
7. Save the exact ComfyUI/node-pack versions and model hashes used for a verified live run.

The local JSON graphs and offline tests do not certify compatibility with every ComfyUI or third-party node-pack version.
