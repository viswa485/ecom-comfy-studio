# Ecom Studio ComfyUI Custom Nodes

This package implements four portfolio-specific ComfyUI nodes using the standard
V1 `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, and `NODE_CLASS_MAPPINGS`
contract. The implementations use only the Python standard library and are
unit-testable without starting ComfyUI.

| Node | Purpose |
| --- | --- |
| `EcomSKUValidator` | Reject missing or malformed SKU and campaign metadata before generation |
| `EcomBrandPrompt` | Build an inspectable prompt from brand tone, color direction and hard constraints |
| `EcomConsentRegistryGate` | Check consent status, SKU, purpose and validity against registry JSON |
| `EcomAssetReleaseGate` | Require QA PASS, verified consent and explicit human approval before release |

## Install

Copy the `ecom_studio_nodes` directory into your ComfyUI installation:

```bash
cp -R custom_nodes/ecom_studio_nodes "$COMFYUI_ROOT/custom_nodes/"
```

Restart ComfyUI and confirm the nodes appear under **Ecom Studio**.

## Important boundaries

- Supply the registry JSON as an explicit workflow input. Do not paste personal data or
  raw legal documents into workflow history; use opaque references to an approved
  consent system in a real deployment.
- The included demo registry is synthetic test data only. It is not legal evidence.
- The release node deliberately blocks a `PASS` asset until a human approval signal
  is supplied. This is a graph-level guardrail, not an access-control boundary: a
  Boolean widget can be changed by an operator. Production approval must be emitted by
  an authenticated review service and checked by trusted orchestration.
- The Python batch runner independently verifies the registry before generation when
  `--require-consent` is used. Do not treat a hand-edited workflow Boolean as consent evidence.
- This package is designed for ComfyUI's V1 custom-node interface. It has not yet
  been smoke-tested inside a live ComfyUI installation in this change set.
