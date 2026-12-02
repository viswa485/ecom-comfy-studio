#!/usr/bin/env python3
"""Render a PNG run report from the batch_summary.json produced by a real CLI run.

The image is a report-style visualization of measured run output, not a capture of
ComfyUI's UI and not a generated fashion asset.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render(summary_path: Path, output_path: Path) -> None:
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    assets = summary.get("assets", [])
    counts = summary.get("counts_by_decision", {})
    by_workflow: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for asset in assets:
        by_workflow[str(asset.get("workflow_name", "unknown"))].append(asset)

    width, height = 1600, 1000
    image = Image.new("RGB", (width, height), "#0b1020")
    draw = ImageDraw.Draw(image)

    f_title = _font(42, True)
    f_sub = _font(19)
    f_label = _font(15, True)
    f_metric = _font(36, True)
    f_body = _font(18)
    f_small = _font(14)
    f_mono = _font(16)

    # Header
    draw.rounded_rectangle(
        (48, 42, 1552, 198), radius=24, fill="#131d32", outline="#263650", width=2
    )
    draw.text((82, 72), "ECOM COMFY STUDIO", font=f_label, fill="#67e8f9")
    draw.text((82, 103), "Mock execution report", font=f_title, fill="#f8fafc")
    draw.text(
        (84, 162),
        "Generated from the CLI batch summary produced by this run",
        font=f_sub,
        fill="#9fb1c9",
    )
    draw.rounded_rectangle((1290, 72, 1508, 118), radius=20, fill="#173a38", outline="#2dd4bf")
    draw.text((1335, 85), "OFFLINE MOCK", font=f_label, fill="#99f6e4")

    # KPI cards
    metrics = [
        ("PLANNED JOBS", str(summary.get("total_jobs", 0)), "#60a5fa"),
        ("ASSETS WRITTEN", str(summary.get("total_assets", 0)), "#22d3ee"),
        ("QA PASS", str(counts.get("PASS", 0)), "#34d399"),
        ("FAILED JOBS", str(summary.get("failed_jobs", 0)), "#fbbf24"),
    ]
    x_positions = [48, 432, 816, 1200]
    for (label, value, accent), x in zip(metrics, x_positions, strict=True):
        draw.rounded_rectangle(
            (x, 230, x + 352, 372), radius=20, fill="#131d32", outline="#263650", width=2
        )
        draw.text((x + 26, 254), label, font=f_label, fill="#8fa3bd")
        draw.text((x + 26, 292), value, font=f_metric, fill=accent)

    # Workflow summary
    draw.text((64, 420), "WORKFLOW BREAKDOWN", font=f_label, fill="#67e8f9")
    draw.text((64, 454), "Per-workflow QA results from the batch", font=f_body, fill="#e2e8f0")
    table_top = 510
    draw.rounded_rectangle(
        (48, table_top, 1552, 790), radius=20, fill="#131d32", outline="#263650", width=2
    )
    draw.text((82, 540), "WORKFLOW", font=f_label, fill="#8fa3bd")
    draw.text((720, 540), "ASSETS", font=f_label, fill="#8fa3bd")
    draw.text((900, 540), "PASS", font=f_label, fill="#8fa3bd")
    draw.text((1080, 540), "RETRY / REVIEW", font=f_label, fill="#8fa3bd")
    draw.text((1335, 540), "CONSENT", font=f_label, fill="#8fa3bd")
    draw.line((78, 574, 1520, 574), fill="#334155", width=2)

    names = [
        "01_campaign_relocation",
        "02_digital_avatar_lookbook",
        "03_motion_from_stills",
    ]
    y = 602
    for name in names:
        rows = by_workflow.get(name, [])
        passed = sum(1 for row in rows if row.get("qa_decision") == "PASS")
        other = len(rows) - passed
        verified = sum(1 for row in rows if row.get("consent_verified"))
        draw.text((82, y), name, font=f_mono, fill="#e2e8f0")
        draw.text((720, y), str(len(rows)), font=f_body, fill="#cbd5e1")
        draw.text((900, y), str(passed), font=f_body, fill="#6ee7b7")
        draw.text((1080, y), str(other), font=f_body, fill="#fbbf24")
        draw.text((1335, y), f"{verified}/{len(rows)}", font=f_body, fill="#67e8f9")
        y += 58
    draw.line((78, 776, 1520, 776), fill="#334155", width=1)

    # Footer
    duration = float(summary.get("duration_seconds", 0.0))
    throughput = float(summary.get("jobs_per_minute", 0.0))
    draw.rounded_rectangle(
        (48, 824, 1552, 950), radius=20, fill="#111c30", outline="#263650", width=2
    )
    draw.text((82, 850), f"Runtime: {duration:.2f}s", font=f_body, fill="#e2e8f0")
    draw.text(
        (400, 850), f"Reported throughput: {throughput:.2f} jobs/min", font=f_body, fill="#e2e8f0"
    )
    draw.text((82, 892), "DEMO BOUNDARY", font=f_label, fill="#fbbf24")
    draw.text(
        (250, 892),
        "Deterministic mock renderer - no diffusion inference - no GPU - no live ComfyUI server",
        font=f_small,
        fill="#cbd5e1",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Path to batch_summary.json")
    parser.add_argument("output", type=Path, help="Destination PNG path")
    args = parser.parse_args()
    render(args.summary, args.output)


if __name__ == "__main__":
    main()
