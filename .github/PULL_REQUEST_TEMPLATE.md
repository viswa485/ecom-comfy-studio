## Summary

Describe the problem and the intended change.

## Implementation

- 

## Validation

- [ ] `python -m pytest -q`
- [ ] `ruff check src tests`
- [ ] `python -m pip check`
- [ ] `python -m build --sdist --wheel`
- [ ] Offline dry-run/mock path checked where relevant
- [ ] Live ComfyUI/GPU validation described separately (or explicitly not run)

## Workflow and model dependencies

- [ ] API workflow JSON and node input/output contracts reviewed
- [ ] Required custom-node/model versions and license notes documented
- [ ] No model weights or unlicensed assets included

## Data, privacy and release controls

- [ ] No secrets, personal data, customer images or real consent records added
- [ ] Consent, QA and human-approval trust boundaries remain explicit
- [ ] Any new output paths and user-controlled inputs are validated
