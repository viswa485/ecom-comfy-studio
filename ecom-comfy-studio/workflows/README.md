# ComfyUI Production Workflows

All workflows in this directory are stored in **ComfyUI API-format JSON** so they can be parameterized, hashed for provenance, and submitted directly to `POST /prompt` by `ecom_comfy.comfy_client.ComfyClient`.

## Parameterization Contract (`_meta.ecom_param`)

`patch_workflow()` locates dynamic parameters via `_meta.ecom_param` annotations (with `class_type` fallback for custom graphs):

| `_meta.ecom_param` | Patched Input Keys | Description |
| :--- | :--- | :--- |
| `input_image` | `inputs.image` | Uploaded studio reference garment image |
| `prompt` | `inputs.text` | Replaces `{{CAMPAIGN_BRIEF}}` and `{{LIGHTING_PROMPT}}` |
| `negative_prompt` | `inputs.text` | Optional override for guardrail negative prompts |
| `lighting_preset` | `inputs.lighting_preset`, `color_temperature_k`, `intensity`, `light_direction` | Standardized lighting rig metadata |
| `seed` | `inputs.seed` / `inputs.noise_seed` | Deterministic sampling seed |
| `output_asset` | `inputs.filename_prefix` | Output naming convention (`{sku_id}_{workflow_name}`) |
| `brand_prompt` | `inputs.campaign_brief` | Repository custom node composes the campaign brief, lighting direction, brand tone, color policy and hard product constraints |

---

## Repository custom-node integration

All three workflow JSONs now route their positive prompt through the repository's
`EcomBrandPrompt` V1 custom node:

| Workflow | Brand node | Positive prompt node |
| --- | ---: | ---: |
| `01_campaign_relocation.json` | `18` | `5` |
| `02_digital_avatar_lookbook.json` | `19` | `6` |
| `03_motion_from_stills.json` | `18` | `4` |

The Python workflow patcher updates the custom node's `campaign_brief` field and
preserves the link into `CLIPTextEncode`. It must not replace a node-link pair
with a literal string.

Install the custom node pack using [custom_nodes/README.md](../custom_nodes/README.md).
The other three custom nodes (catalog validator, consent gate and release gate) are
available for reuse in graph-based preflight/review flows. The Python batch runner
performs its own registry check before generation when `--require-consent` is set.

---

## 1. `01_campaign_relocation.json` — Studio-to-Location Campaign Relighting

Relocates a studio garment shot into an editorial campaign environment while locking original garment pixels and seams.

```mermaid
flowchart LR
    subgraph S1["Stage 1: Segmentation"]
        N2["2: LoadImage (input_image)"] --> N3["3: BiRefNetSegmentation"]
        N3 --> N4["4: InvertMask"]
    end

    subgraph S2["Stage 2: Relighting & Inpainting"]
        N1["1: CheckpointLoaderSimple"] --> N5["5: CLIPTextEncode (prompt)"]
        N1 --> N6["6: CLIPTextEncode (negative_prompt)"]
        N5 --> N7["7: ICLightRelightConditioning (lighting_preset)"]
        N6 --> N7
        N3 --> N7
        N2 --> N8["8: VAEEncodeForInpaint"]
        N4 --> N8
    end

    subgraph S3["Stage 3: ControlNet & Sampling"]
        N2 --> N9["9: CannyEdgePreprocessor"]
        N10["10: ControlNetLoader (Canny)"] --> N11["11: ControlNetApplyAdvanced"]
        N7 --> N11
        N9 --> N11
        N11 --> N12["12: KSampler (seed)"]
        N8 --> N12
    end

    subgraph S4["Stage 4: Compositing & Upscale"]
        N12 --> N13["13: VAEDecode"]
        N13 --> N14["14: ImageCompositeMasked"]
        N2 --> N14
        N3 --> N14
        N15["15: UpscaleModelLoader"] --> N16["16: ImageUpscaleWithModel"]
        N14 --> N16
        N16 --> N17["17: SaveImage (output_asset)"]
    end
```

---

## 2. `02_digital_avatar_lookbook.json` — Consented Digital Avatar Try-On

Transfers a studio garment onto a consented digital avatar plate while preserving avatar pose and garment fabric drape.

```mermaid
flowchart LR
    subgraph S1["Stage 1: Dual Segmentation"]
        N2["2: LoadImage Garment (input_image)"] --> N4["4: SAM2GarmentSegment (Garment)"]
        N3["3: LoadImage Avatar Plate"] --> N5["5: SAM2GarmentSegment (Avatar Region)"]
    end

    subgraph S2["Stage 2: Relighting & Garment Transfer"]
        N1["1: CheckpointLoaderSimple"] --> N6["6: CLIPTextEncode (prompt)"]
        N1 --> N7["7: CLIPTextEncode (negative_prompt)"]
        N6 --> N8["8: ICLightRelightConditioning (lighting_preset)"]
        N7 --> N8
        N4 --> N8
        N1 --> N9["9: IPAdapterGarmentTransfer"]
        N4 --> N9
        N3 --> N10["10: VAEEncodeForInpaint"]
        N5 --> N10
    end

    subgraph S3["Stage 3: Pose ControlNet & Sampling"]
        N3 --> N11["11: OpenposePreprocessor"]
        N12["12: ControlNetLoader (OpenPose)"] --> N13["13: ControlNetApplyAdvanced"]
        N8 --> N13
        N11 --> N13
        N9 --> N14["14: KSampler (seed)"]
        N13 --> N14
        N10 --> N14
    end

    subgraph S4["Stage 4: Decode & Upscale"]
        N14 --> N15["15: VAEDecode"]
        N16["16: UpscaleModelLoader"] --> N17["17: ImageUpscaleWithModel"]
        N15 --> N17
        N17 --> N18["18: SaveImage (output_asset)"]
    end
```

---

## 3. `03_motion_from_stills.json` — E-Commerce PDP Motion from Hero Still

Animates a hero studio still into a smooth looping PDP clip using Depth ControlNet + AnimateDiff + RIFE frame interpolation.

```mermaid
flowchart LR
    subgraph S1["Stage 1: Segmentation"]
        N2["2: LoadImage Hero Still (input_image)"] --> N3["3: BiRefNetSegmentation"]
    end

    subgraph S2["Stage 2: Temporal Relighting"]
        N1["1: CheckpointLoaderSimple"] --> N4["4: CLIPTextEncode (prompt)"]
        N1 --> N5["5: CLIPTextEncode (negative_prompt)"]
        N4 --> N6["6: ICLightRelightConditioning (lighting_preset)"]
        N5 --> N6
        N3 --> N6
    end

    subgraph S3["Stage 3: Depth ControlNet & AnimateDiff"]
        N7["7: ADE_LoadAnimateDiffModel"] --> N8["8: ADE_ApplyAnimateDiffModelSimple"]
        N1 --> N8
        N2 --> N9["9: DepthAnythingPreprocessor"]
        N10["10: ControlNetLoader (Depth)"] --> N11["11: ControlNetApplyAdvanced"]
        N6 --> N11
        N9 --> N11
        N2 --> N12["12: VAEEncode"] --> N13["13: RepeatLatentBatch (16 frames)"]
        N8 --> N14["14: KSampler (seed)"]
        N11 --> N14
        N13 --> N14
    end

    subgraph S4["Stage 4: Decode, Interpolate & Video Export"]
        N14 --> N15["15: VAEDecode"]
        N15 --> N16["16: RIFE_VFI (2x Interpolation)"]
        N16 --> N17["17: VHS_VideoCombine (output_asset)"]
    end
```
