# `ecom-comfy-studio`

Production-ready Python 3.12 repository for scalable fashion e-commerce GenAI asset production orchestrated via **ComfyUI**.

## Pipeline Architecture

```mermaid
flowchart LR
    CSV["data/catalog_sample.csv"] --> CLI["batch_runner.py (Typer CLI)"]
    WF["workflows/*.json"] --> CLI
    CLI --> CLIENT["comfy_client.py (REST + WS / --mock)"]
    CLIENT --> ASSETS["Generated PNG / WebP Assets"]
    ASSETS --> QA["qa_gate.py (Masked SSIM + HSV Delta)"]
    QA -->|RETRY| CLIENT
    QA -->|PASS / HUMAN_REVIEW| PROV["provenance.py (SHA-256 + Consent)"]
    PROV --> OUT["outputs/ (Assets, .qa.json, .provenance.json, batch_summary.json)"]
```

## Core Modules

- **[comfy_client.py](src/ecom_comfy/comfy_client.py)**: Async ComfyUI REST + WebSocket client (`ComfyClient`) with exponential-backoff HTTP retries, WebSocket timeout guards, progress callbacks, `/system_stats` health checks, workflow parameter patching (`_meta.ecom_param`), and deterministic `--mock` rendering.
- **[batch_runner.py](src/ecom_comfy/batch_runner.py)**: Typer CLI reading `data/catalog_sample.csv`, validating inputs (`--dry-run`), running concurrent SKU × workflow jobs with automatic QA retries (`--max-retries`), per-job error isolation, and Rich progress/summary reporting.
- **[qa_gate.py](src/ecom_comfy/qa_gate.py)**: Automated Visual QA evaluator using Pillow, NumPy, and OpenCV:
  - Extracts a garment foreground mask on the studio reference shot.
  - Computes **Gaussian-windowed masked SSIM**, **soft-binned HSV Bhattacharyya color delta**, **Laplacian sharpness ratio**, **minimum resolution**, and **aspect-ratio delta**.
  - Classifies each asset as `PASS`, `RETRY`, or `HUMAN_REVIEW`.
- **[provenance.py](src/ecom_comfy/provenance.py)**: Emits a compliance JSON manifest per asset (`workflow_hash`, `patched_workflow_hash`, `model_consent_id`, `consent_verified`, `seed`, UTC ISO-8601 `timestamp`, source/output SHA-256 digests, and `qa_metrics`).
- **[workflows/](workflows/README.md)**: Three ComfyUI API-format workflows (`01_campaign_relocation.json`, `02_digital_avatar_lookbook.json`, `03_motion_from_stills.json`) documented with Mermaid node graphs.

## Visual QA Decision Matrix

| Verdict | Masked SSIM | Masked Color Delta | Resolution & Aspect Ratio | Action |
| :--- | :--- | :--- | :--- | :--- |
| `PASS` | `>= 0.85` | `<= 0.15` | `>= 512x512`, AR delta `<= 5%` | Ready for CDN / PDP |
| `RETRY` | `0.65 - 0.85` | `0.15 - 0.30` | Below min res or AR delta `5% - 25%` | Auto-retried with new seed |
| `HUMAN_REVIEW` | `< 0.65` | `> 0.30` | AR delta `> 25%` | Escalated to creative QA |

## Quickstart (`uv` + Python 3.12)

```bash
uv sync --extra dev
```

Validate catalog, images, workflows, and consent IDs without running generation:

```bash
uv run ecom-comfy --dry-run --require-consent
```

Run the full batch pipeline in deterministic `--mock` mode:

```bash
uv run ecom-comfy --csv data/catalog_sample.csv --mock --lighting golden_hour --output-dir outputs
```

Run against a live ComfyUI GPU server:

```bash
uv run ecom-comfy --csv data/catalog_sample.csv --comfy-url http://127.0.0.1:8188 --lighting studio_softbox
```

Run tests and linting:

```bash
uv run pytest -v
uv run ruff check src tests
```
