# Workflow dependencies and compatibility

The graphs are ComfyUI API-format JSON. Their `class_type` names are the executable contract. Built-in ComfyUI nodes are not listed below; install the custom node packs and model files needed for the non-core nodes.

## Repository-specific node pack

Copy `custom_nodes/ecom_studio_nodes` into `ComfyUI/custom_nodes/`, restart ComfyUI and confirm the following names appear:

- `EcomBrandPrompt` — used by all three workflow JSONs.
- `EcomSKUValidator`
- `EcomConsentRegistryGate`
- `EcomAssetReleaseGate`

The latter three are reusable preflight/review nodes; the existing graphs primarily integrate the prompt-composition node. Python batch orchestration performs the registry-backed consent verification and provenance generation outside the ComfyUI server process.

## Third-party node families referenced by the workflow JSONs

| Workflow class types | Likely node pack / source | Repository |
| --- | --- | --- |
| `BiRefNetSegmentation` | BiRefNet custom-node implementation | [ComfyUI-BiRefNet-ZHO](https://github.com/shadel/ComfyUI-BiRefNet-ZHO) or [ComfyUI_BiRefNet_ll](https://github.com/lldacing/ComfyUI_BiRefNet_ll) |
| `ICLightRelightConditioning` | IC-Light nodes | [ComfyUI-IC-Light-Native](https://github.com/huchenlei/ComfyUI-IC-Light-Native) or [ComfyUI-IC-Light](https://github.com/kijai/ComfyUI-IC-Light) |
| `IPAdapterModelLoader`, `IPAdapterAdvanced` | SDXL IP-Adapter Plus image conditioning | [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) |
| `CannyEdgePreprocessor`, `OpenposePreprocessor`, `DepthAnythingPreprocessor` | ControlNet auxiliary preprocessors | [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) |
| `ADE_LoadAnimateDiffModel`, `ADE_ApplyAnimateDiffModelSimple` | AnimateDiff Evolved | [ComfyUI-AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) |
| `RIFE_VFI` | Frame interpolation | [ComfyUI-Frame-Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) |
| `VHS_VideoCombine` | Video Helper Suite | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) |

**Compatibility warning:** the table maps the current workflow's class names to likely upstream packs; it does not certify that every class name is exported by every current pack version. Open each graph in the target ComfyUI UI, search the installed node list for every exact `class_type`, and pin the known-working repository commit. Do not treat this list as an automated installer or a tested lockfile.

## Additional input files for the avatar lookbook graph

The Python client uploads the catalog's studio garment image to ComfyUI and patches only the node explicitly tagged with `ecom_param: input_image`. The avatar and mask nodes are deliberately separate inputs and must already exist in ComfyUI's input directory:

- `consented_avatar_base.png` — an approved avatar pose plate with a documented permission scope.
- `garment_alpha_mask.png` — a prepared mask for the source garment foreground used by the relighting node.
- `avatar_tryon_mask.png` — a prepared target-region mask for inpainting and IP-Adapter attention.

Prepare masks outside the graph or with a validated segmentation process. Preview mask polarity in ComfyUI before generation; invert where necessary so the intended target region is selected for inpainting. These assets are not included in the repository. The sample catalog does not contain a real avatar or real consent evidence.

## Model files to provision separately

The JSON graphs also expect compatible model files, typically including:

- A checkpoint appropriate to the workflow architecture.
- The matching ControlNet weights (Canny, OpenPose or Depth as applicable).
- A compatible upscaler model for the two still-image workflows.
- BiRefNet and/or SAM2 segmentation weights.
- An AnimateDiff motion module and VAE/checkpoint combination for the motion graph.
- RIFE interpolation weights for the selected VFI implementation.

Model filenames and folder locations vary by ComfyUI version and node pack. Keep model provenance, license terms and SHA-256 hashes in the deployment's own model manifest. No third-party model weights are bundled in this repository.

## Recommended validation order

1. Start ComfyUI with custom-node import logging visible.
2. Confirm the repository-specific `EcomBrandPrompt` node loads.
3. Open and validate `01_campaign_relocation.json`.
4. Validate `02_digital_avatar_lookbook.json` with a separate approved avatar plate.
5. Validate `03_motion_from_stills.json` and inspect the resulting video container, frame rate and duration.
6. Run a one-SKU live execution before increasing concurrency.
7. Save the ComfyUI version, node pack commit SHAs, model hashes and test output alongside the deployment record.
