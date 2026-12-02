# Contributing

Thank you for taking the time to improve Ecom Comfy Studio.

## Development setup

Use Python 3.12 or newer from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Or using `uv`:

```bash
uv sync --extra dev
```

## Before opening a pull request

Run the same core checks as CI:

```bash
python -m pytest -q
ruff check src tests custom_nodes scripts
ruff format --check src tests custom_nodes scripts
mypy
python -m pip check
python -m build --sdist --wheel
```

Validate the documented offline path:

```bash
ecom-comfy run --dry-run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --require-consent \
  --consent-registry data/consent_registry.demo.json

ecom-comfy run \
  --csv data/catalog_sample.csv \
  --workflows-dir workflows \
  --output-dir outputs/demo \
  --mock \
  --require-consent \
  --consent-registry data/consent_registry.demo.json \
  --html-report outputs/demo/batch_report.html
```

## Engineering expectations

- Keep changes focused. Explain the behavior change and the reason for it.
- Add regression tests for bug fixes and tests for new behavior.
- Keep I/O, network calls, and filesystem mutations explicit. Prefer fail-closed behavior for consent, QA evidence, and supplied masks.
- Do not retry non-idempotent operations automatically unless an idempotency guarantee exists.
- Do not add customer images, personal data, consent evidence, model checkpoints, API tokens, `__pycache__` binaries, or generated assets to the repository.
- Do not present mock output as diffusion inference, benchmark scores, or live ComfyUI validation.
- Document upstream node-pack/model versions and license constraints when introducing dependencies.
- Keep README and workflow documentation synchronized with CLI changes.

## ComfyUI and model changes

A JSON contract test is not a live workflow smoke test. When changing a graph or custom node, document the ComfyUI version, custom-node commit, required model files, and exact validation environment. Mark GPU/live checks separately from offline CI. Do not publish model rankings without a consistent manually annotated dataset and a held-out evaluation split.

## Pull request checklist

- [ ] Tests cover the change and all CI checks pass (`pytest`, `ruff check`, `ruff format --check`, `mypy`).
- [ ] CLI help and examples are updated when commands or options change.
- [ ] Workflow node classes and required inputs are documented.
- [ ] Security, privacy, consent, and licensing implications are addressed.
- [ ] Mock validation and live/GPU validation are clearly distinguished.
- [ ] No secrets, private data, large model files, or unlicensed assets are included.
