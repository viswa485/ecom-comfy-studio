# Ecom Studio ComfyUI custom nodes

This package implements five portfolio-specific nodes using the ComfyUI V1 custom-node contract: `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION` and `NODE_CLASS_MAPPINGS`.

| Node | Purpose |
| --- | --- |
| `EcomBrandPrompt` | Compose an inspectable campaign prompt from brand tone, color direction and product constraints |
| `EcomSKUValidator` | Reject missing or malformed SKU and campaign metadata |
| `EcomConsentRegistryGate` | Check consent status, SKU, purpose and validity against registry JSON |
| `EcomAssetReleaseGate` | Require QA PASS, verified consent and a human approval signal |
| `EcomCameraMotion` | Generate a deterministic pan/zoom sequence from a still image |

## Install

Copy the `ecom_studio_nodes` directory into your ComfyUI installation:

```bash
cp -R custom_nodes/ecom_studio_nodes "$COMFYUI_ROOT/custom_nodes/"
```

Restart ComfyUI and confirm the nodes appear under **Ecom Studio**.

## Testability

The prompt, SKU, consent and release-gate helpers use Python's standard library and are unit-testable without starting ComfyUI. The camera-motion helper uses OpenCV and NumPy; the ComfyUI node adapter converts between the ComfyUI IMAGE tensor and NumPy frames using PyTorch.

## Trust boundaries

- The included consent registry is synthetic demo data only. It is not legal evidence.
- The release node is a graph-level guardrail, not an access-control boundary: an operator can change a Boolean widget. Production approval must be emitted by an authenticated review service and checked by trusted orchestration.
- The Python batch runner independently verifies the registry before generation when `--require-consent` is set.
- Pin the ComfyUI version and node-pack dependencies before live deployment. This package has not been smoke-tested inside a live ComfyUI installation in this project.
