"""Static offline HTML review report generator for Ecom Comfy Studio batch runs."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}


def _safe_relpath(target: str | None, base_dir: Path) -> str | None:
    if not target:
        return None
    target_path = Path(target)
    try:
        rel = os.path.relpath(target_path.resolve(), base_dir.resolve())
        return Path(rel).as_posix()
    except OSError:
        return target


def _read_optional_json(path_str: str | None) -> dict[str, Any]:
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _badge_class(decision: str) -> str:
    upper = decision.upper()
    if upper == "PASS":
        return "badge-pass"
    if upper == "RETRY":
        return "badge-retry"
    return "badge-review"


def _render_media_preview(asset_path_str: str, rel_url: str | None, alt: str) -> str:
    suffix = Path(asset_path_str).suffix.lower()
    safe_url = html.escape(rel_url or asset_path_str)
    safe_alt = html.escape(alt)
    if suffix in _IMAGE_EXTENSIONS:
        return (
            f'<a href="{safe_url}" target="_blank" rel="noopener">'
            f'<img src="{safe_url}" alt="{safe_alt}" loading="lazy"/>'
            "</a>"
        )
    if suffix in _VIDEO_EXTENSIONS:
        return (
            f'<video controls preload="metadata" src="{safe_url}">'
            f'<a href="{safe_url}">Open video</a>'
            "</video>"
        )
    return f'<a href="{safe_url}" target="_blank" rel="noopener">Open artifact</a>'


def render_batch_html_report(summary_path: Path, output_html: Path) -> Path:
    """Render a self-contained static HTML visual QA and review report."""
    if not summary_path.is_file():
        raise FileNotFoundError(f"Batch summary JSON not found: {summary_path}")

    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or "assets" not in summary:
        raise ValueError(f"Invalid batch summary JSON structure: {summary_path}")

    output_html.parent.mkdir(parents=True, exist_ok=True)
    report_dir = output_html.parent
    counts = summary.get("counts_by_decision", {})
    assets: list[dict[str, Any]] = list(summary.get("assets", []))
    errors: list[dict[str, Any]] = list(summary.get("errors", []))
    mode_label = "OFFLINE MOCK" if summary.get("mock_mode") else "LIVE COMFYUI"

    cards_html: list[str] = []
    for asset in assets:
        qa_payload = _read_optional_json(asset.get("qa_report_path"))
        prov_payload = _read_optional_json(asset.get("provenance_path"))
        raw_metrics = qa_payload.get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        raw_reasons = qa_payload.get("reasons")
        reasons = raw_reasons if isinstance(raw_reasons, list) else []

        sku_id = str(asset.get("sku_id", ""))
        wf_name = str(asset.get("workflow_name", ""))
        decision = str(asset.get("qa_decision", "HUMAN_REVIEW"))
        asset_path = str(asset.get("asset_path", ""))
        ref_path = str(qa_payload.get("reference_image_path") or "")
        prov_path = str(asset.get("provenance_path", ""))

        rel_asset = _safe_relpath(asset_path, report_dir)
        rel_ref = _safe_relpath(ref_path, report_dir) if ref_path else None

        ssim = float(asset.get("ssim_garment", 0.0))
        color_delta = float(asset.get("color_histogram_delta", 0.0))
        sharpness = metrics.get("sharpness_ratio", "n/a")
        mask_source = qa_payload.get("garment_mask_source", "n/a")
        consent_ok = bool(asset.get("consent_verified", False))
        release_status = str(prov_payload.get("release_status", "UNKNOWN"))

        ref_block = (
            _render_media_preview(ref_path, rel_ref, f"{sku_id} reference")
            if ref_path
            else '<div class="empty-preview">No reference path</div>'
        )
        gen_block = _render_media_preview(asset_path, rel_asset, f"{sku_id} {wf_name}")
        reasons_list = "".join(f"<li>{html.escape(str(r))}</li>" for r in reasons[:4])
        reasons_html = f'<ul class="reasons">{reasons_list}</ul>' if reasons_list else ""

        cards_html.append(
            f"""
            <article class="card">
              <header class="card-head">
                <div>
                  <span class="sku">{html.escape(sku_id)}</span>
                  <h3>{html.escape(wf_name)}</h3>
                </div>
                <span class="badge {_badge_class(decision)}">{html.escape(decision)}</span>
              </header>
              <div class="media-grid">
                <figure>
                  <figcaption>Studio Reference</figcaption>
                  {ref_block}
                </figure>
                <figure>
                  <figcaption>Generated Output</figcaption>
                  {gen_block}
                </figure>
              </div>
              <dl class="metrics">
                <div><dt>SSIM (masked)</dt><dd>{ssim:.4f}</dd></div>
                <div><dt>Color Delta</dt><dd>{color_delta:.4f}</dd></div>
                <div><dt>Sharpness Ratio</dt><dd>{html.escape(str(sharpness))}</dd></div>
                <div><dt>Mask Source</dt><dd>{html.escape(str(mask_source))}</dd></div>
                <div><dt>Consent</dt><dd>{"VERIFIED" if consent_ok else "UNVERIFIED"}</dd></div>
                <div><dt>Release Status</dt><dd>{html.escape(release_status)}</dd></div>
              </dl>
              {reasons_html}
              <footer class="card-foot">
                <code>{html.escape(prov_path)}</code>
              </footer>
            </article>
            """
        )

    errors_html = ""
    if errors:
        error_rows = "".join(
            f"<li><strong>{html.escape(str(err.get('sku_id')))} / "
            f"{html.escape(str(err.get('workflow_name')))}</strong>: "
            f"{html.escape(str(err.get('error')))}</li>"
            for err in errors
        )
        errors_html = f'<section class="errors"><h2>Failed Jobs</h2><ul>{error_rows}</ul></section>'

    planned_jobs = int(summary.get("total_jobs", 0))
    total_assets = int(summary.get("total_assets", 0))
    pass_count = int(counts.get("PASS", 0))
    review_count = int(counts.get("HUMAN_REVIEW", 0))
    retry_count = int(counts.get("RETRY", 0))
    failed_count = int(summary.get("failed_jobs", 0))
    catalog_csv = html.escape(str(summary.get("catalog_csv", "")))
    lighting_preset = html.escape(str(summary.get("lighting_preset", "")))
    duration = float(summary.get("duration_seconds", 0.0))

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Ecom Comfy Studio — Batch Review Report</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0b1020;
      --panel: #131d32;
      --border: #263650;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --pass: #10b981;
      --retry: #f59e0b;
      --review: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 2rem;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1360px; margin: 0 auto; }}
    .hero {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.5rem;
      margin-bottom: 1.5rem;
    }}
    .hero h1 {{ margin: 0.2rem 0 0; font-size: 1.6rem; }}
    .eyebrow {{
      color: var(--accent);
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.08em;
    }}
    .subtitle {{ color: var(--muted); margin: 0.35rem 0 0; font-size: 0.92rem; }}
    .mode-pill {{
      border: 1px solid var(--accent);
      color: #bae6fd;
      padding: 0.35rem 0.75rem;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 700;
      white-space: nowrap;
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 1rem;
      margin-bottom: 1.75rem;
    }}
    .kpi {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.2rem;
    }}
    .kpi span {{ display: block; color: var(--muted); font-size: 0.75rem; font-weight: 600; }}
    .kpi strong {{ font-size: 1.65rem; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(430px, 1fr));
      gap: 1.25rem;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.15rem;
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }}
    .card-head {{ display: flex; justify-content: space-between; align-items: start; gap: 1rem; }}
    .sku {{ color: var(--accent); font-size: 0.8rem; font-weight: 700; }}
    .card-head h3 {{ margin: 0.15rem 0 0; font-size: 1.05rem; }}
    .badge {{
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .badge-pass {{
      background: rgba(16, 185, 129, 0.18);
      color: #6ee7b7;
      border: 1px solid var(--pass);
    }}
    .badge-retry {{
      background: rgba(245, 158, 11, 0.18);
      color: #fcd34d;
      border: 1px solid var(--retry);
    }}
    .badge-review {{
      background: rgba(239, 68, 68, 0.18);
      color: #fca5a5;
      border: 1px solid var(--review);
    }}
    .media-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }}
    figure {{
      margin: 0;
      background: #0d1526;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.5rem;
    }}
    figcaption {{ color: var(--muted); font-size: 0.75rem; margin-bottom: 0.4rem; }}
    img, video {{
      width: 100%;
      max-height: 280px;
      object-fit: contain;
      border-radius: 6px;
      display: block;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 0.6rem;
      margin: 0;
      padding: 0.75rem;
      background: #0d1526;
      border-radius: 10px;
    }}
    .metrics dt {{ color: var(--muted); font-size: 0.72rem; }}
    .metrics dd {{ margin: 0.1rem 0 0; font-size: 0.88rem; font-weight: 600; }}
    .reasons {{ margin: 0; padding-left: 1.2rem; color: #cbd5e1; font-size: 0.84rem; }}
    .card-foot {{ color: var(--muted); font-size: 0.74rem; word-break: break-all; }}
    .errors {{
      margin-top: 1.5rem;
      background: rgba(239, 68, 68, 0.12);
      border: 1px solid var(--review);
      border-radius: 12px;
      padding: 1rem 1.25rem;
    }}
  </style>
</head>
<body>
  <main class="wrap">
    <section class="hero">
      <div>
        <div class="eyebrow">ECOM COMFY STUDIO</div>
        <h1>Visual QA &amp; Provenance Review Report</h1>
        <p class="subtitle">
          Catalog: {catalog_csv} &bull;
          Lighting: {lighting_preset} &bull;
          Runtime: {duration:.2f}s
        </p>
      </div>
      <span class="mode-pill">{mode_label}</span>
    </section>

    <section class="kpis">
      <div class="kpi"><span>PLANNED JOBS</span><strong>{planned_jobs}</strong></div>
      <div class="kpi"><span>ASSETS WRITTEN</span><strong>{total_assets}</strong></div>
      <div class="kpi"><span>QA PASS</span><strong>{pass_count}</strong></div>
      <div class="kpi"><span>HUMAN REVIEW</span><strong>{review_count}</strong></div>
      <div class="kpi"><span>RETRY</span><strong>{retry_count}</strong></div>
      <div class="kpi"><span>FAILED JOBS</span><strong>{failed_count}</strong></div>
    </section>

    <section class="cards">
      {"".join(cards_html)}
    </section>
    {errors_html}
  </main>
</body>
</html>
"""
    output_html.write_text(document, encoding="utf-8")
    return output_html
