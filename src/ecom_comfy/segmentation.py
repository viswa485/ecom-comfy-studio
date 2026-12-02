"""Fashion segmentation benchmark, mask refinement, and live ComfyUI runner.

The benchmark deliberately compares masks against manually annotated ground truth.
It never treats heuristic QA coverage as model accuracy.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ecom_comfy.comfy_client import ComfyClient

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MODEL_CONFIGS: dict[str, dict[str, str]] = {
    "birefnet": {
        "display_name": "BiRefNet foreground",
        "node_class": "BiRefNetRMBG",
        "workflow": "04_segmentation_birefnet.json",
        "scope": (
            "General foreground extraction; comparable to garment masks only "
            "on isolated product shots."
        ),
    },
    "clothes_segment": {
        "display_name": "Clothes Segment",
        "node_class": "ClothesSegment",
        "workflow": "05_segmentation_clothes.json",
        "scope": "SegFormer clothes parsing with selected clothing classes.",
    },
    "fashion_segment": {
        "display_name": "Fashion Segment",
        "node_class": "FashionSegmentClothing",
        "workflow": "06_segmentation_fashion.json",
        "scope": "SegFormer fashion parsing with selected apparel classes.",
    },
}


def _as_binary(mask: np.ndarray) -> np.ndarray:
    """Convert a 2-D boolean, normalized float, or grayscale mask to bool."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected a single-channel 2-D mask, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.floating) and arr.size and float(np.nanmax(arr)) <= 1.0:
        return np.asarray(np.nan_to_num(arr, nan=0.0) >= 0.5, dtype=np.bool_)
    return np.asarray(np.nan_to_num(arr, nan=0.0) >= 128, dtype=np.bool_)


def load_binary_mask(mask_path: Path) -> np.ndarray:
    """Load a single-channel mask as a boolean array."""
    if not mask_path.is_file():
        raise FileNotFoundError(f"Segmentation mask not found: {mask_path}")
    try:
        with Image.open(mask_path) as image:
            return _as_binary(np.asarray(image.convert("L"), dtype=np.uint8))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unable to read segmentation mask {mask_path}: {exc}") from exc


def mask_metrics(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    *,
    boundary_tolerance_px: int = 2,
) -> dict[str, float]:
    """Compute binary-mask IoU, Dice, precision, recall and tolerant boundary F1."""
    if boundary_tolerance_px < 0:
        raise ValueError("boundary_tolerance_px must be >= 0")
    truth = _as_binary(ground_truth)
    predicted = _as_binary(prediction)
    if truth.shape != predicted.shape:
        raise ValueError(
            f"Mask dimensions differ: ground truth {truth.shape}, prediction {predicted.shape}"
        )

    intersection = int(np.logical_and(truth, predicted).sum())
    truth_count = int(truth.sum())
    prediction_count = int(predicted.sum())
    union = int(np.logical_or(truth, predicted).sum())

    iou = intersection / union if union else 1.0
    dice_denominator = truth_count + prediction_count
    dice = (2 * intersection / dice_denominator) if dice_denominator else 1.0
    precision = (
        intersection / prediction_count if prediction_count else (1.0 if not truth_count else 0.0)
    )
    recall = intersection / truth_count if truth_count else (1.0 if not prediction_count else 0.0)

    kernel_size = max(1, boundary_tolerance_px * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    truth_u8 = truth.astype(np.uint8)
    prediction_u8 = predicted.astype(np.uint8)
    truth_boundary = truth_u8.astype(bool) & (
        cv2.erode(truth_u8, np.ones((3, 3), np.uint8), iterations=1) == 0
    )
    prediction_boundary = prediction_u8.astype(bool) & (
        cv2.erode(prediction_u8, np.ones((3, 3), np.uint8), iterations=1) == 0
    )

    truth_boundary_count = int(truth_boundary.sum())
    prediction_boundary_count = int(prediction_boundary.sum())
    if not truth_boundary_count and not prediction_boundary_count:
        boundary_f1 = 1.0
    elif not truth_boundary_count or not prediction_boundary_count:
        boundary_f1 = 0.0
    else:
        truth_dilated = cv2.dilate(truth_boundary.astype(np.uint8), kernel) > 0
        prediction_dilated = cv2.dilate(prediction_boundary.astype(np.uint8), kernel) > 0
        boundary_precision = (
            float(np.logical_and(prediction_boundary, truth_dilated).sum())
            / prediction_boundary_count
        )
        boundary_recall = (
            float(np.logical_and(truth_boundary, prediction_dilated).sum()) / truth_boundary_count
        )
        boundary_f1 = (
            2.0 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall)
            if boundary_precision + boundary_recall
            else 0.0
        )

    return {
        "iou": round(float(iou), 6),
        "dice": round(float(dice), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "boundary_f1": round(float(boundary_f1), 6),
    }


def refine_mask_array(
    mask: np.ndarray,
    *,
    min_component_area: int = 64,
    max_hole_area: int = 64,
    open_kernel_size: int = 0,
    close_kernel_size: int = 3,
    feather_radius: float = 0.0,
) -> np.ndarray:
    """Remove small foreground islands, fill small holes and optionally feather edges.

    Areas are absolute pixel counts. Kernel sizes must be zero or odd integers.
    The returned mask is uint8 with values from 0 to 255.
    """
    if min_component_area < 0 or max_hole_area < 0:
        raise ValueError("component and hole areas must be >= 0")
    if open_kernel_size < 0 or close_kernel_size < 0:
        raise ValueError("morphology kernel sizes must be >= 0")
    for value in (open_kernel_size, close_kernel_size):
        if value not in (0, 1) and value % 2 == 0:
            raise ValueError("morphology kernel sizes must be odd")
    if feather_radius < 0:
        raise ValueError("feather_radius must be >= 0")

    binary = _as_binary(mask).astype(np.uint8) * 255
    if min_component_area > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (binary > 0).astype(np.uint8), connectivity=8
        )
        cleaned = np.zeros_like(binary)
        for label in range(1, count):
            if int(stats[label, cv2.CC_STAT_AREA]) >= min_component_area:
                cleaned[labels == label] = 255
        binary = cleaned

    if max_hole_area > 0:
        inverse = (binary == 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=8)
        height, width = binary.shape
        for label in range(1, count):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            component_width = int(stats[label, cv2.CC_STAT_WIDTH])
            component_height = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])
            touches_border = (
                x == 0 or y == 0 or x + component_width >= width or y + component_height >= height
            )
            if not touches_border and area <= max_hole_area:
                binary[labels == label] = 255

    for size, operation in (
        (open_kernel_size, cv2.MORPH_OPEN),
        (close_kernel_size, cv2.MORPH_CLOSE),
    ):
        if size > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            binary = np.asarray(cv2.morphologyEx(binary, operation, kernel), dtype=np.uint8)

    if feather_radius > 0:
        kernel_size = max(3, int(round(feather_radius * 6)) | 1)
        binary = np.asarray(
            cv2.GaussianBlur(binary, (kernel_size, kernel_size), feather_radius),
            dtype=np.uint8,
        )
    return np.clip(binary, 0, 255).astype(np.uint8)


def refine_mask_file(
    input_path: Path,
    output_path: Path,
    **options: Any,
) -> Path:
    """Refine a mask image and save the result as an 8-bit PNG."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input mask not found: {input_path}")
    with Image.open(input_path) as image:
        source = np.asarray(image.convert("L"), dtype=np.uint8)
    refined = refine_mask_array(source, **options)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(refined, mode="L").save(output_path, format="PNG")
    return output_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _vram_used_mb(stats: dict[str, Any]) -> float | None:
    """Read the highest device memory use from ComfyUI's system_stats response."""
    usages: list[float] = []
    for device in stats.get("devices", []):
        total = device.get("torch_vram_total") or device.get("vram_total")
        free = device.get("torch_vram_free") or device.get("vram_free")
        if isinstance(total, (int, float)) and isinstance(free, (int, float)) and total >= free:
            usages.append((float(total) - float(free)) / (1024 * 1024))
    return max(usages) if usages else None


async def _sample_vram(
    client: ComfyClient,
    stop_event: asyncio.Event,
    samples: list[float],
) -> None:
    while not stop_event.is_set():
        try:
            stats = await client.health_check()
            used = _vram_used_mb(stats)
            if used is not None:
                samples.append(used)
        except Exception as exc:  # Telemetry must not cancel the actual model run.
            logger.debug("Could not sample ComfyUI VRAM usage: %s", exc)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=1.0)
        except TimeoutError:
            continue


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), percentile)), 3)


def _mean_metric(metrics: list[dict[str, float]], metric_name: str) -> float | None:
    """Return a rounded mean for one metric, or None when no run succeeded."""
    if not metrics:
        return None
    return round(float(np.mean([row[metric_name] for row in metrics])), 6)


def _summarize_model(
    model_id: str,
    rows: list[dict[str, Any]],
    expected_samples: int,
) -> dict[str, Any]:
    successful = [row for row in rows if row.get("metrics")]
    metrics = [row["metrics"] for row in successful]
    runtimes = [float(row["end_to_end_seconds"]) for row in successful]
    vram = [
        float(row["sampled_vram_delta_mb"])
        for row in successful
        if row.get("sampled_vram_delta_mb") is not None
    ]
    is_balanced = len(successful) == expected_samples
    result: dict[str, Any] = {
        "model_id": model_id,
        **MODEL_CONFIGS[model_id],
        "successful_samples": len(successful),
        "expected_samples": expected_samples,
        "balanced": is_balanced,
        "mean_iou": _mean_metric(metrics, "iou"),
        "mean_dice": _mean_metric(metrics, "dice"),
        "mean_precision": _mean_metric(metrics, "precision"),
        "mean_recall": _mean_metric(metrics, "recall"),
        "mean_boundary_f1": _mean_metric(metrics, "boundary_f1"),
        "median_end_to_end_seconds": _percentile(runtimes, 50),
        "p95_end_to_end_seconds": _percentile(runtimes, 95),
        "max_sampled_vram_delta_mb": round(max(vram), 3) if vram else None,
    }
    return result


async def run_live_segmentation_benchmark(
    *,
    images_dir: Path,
    ground_truth_dir: Path,
    workflow_dir: Path,
    output_dir: Path,
    comfy_url: str = "http://127.0.0.1:8188",
    timeout_seconds: float = 600.0,
    boundary_tolerance_px: int = 2,
    model_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run each selected ComfyUI-RMBG workflow on every image and score its mask.

    This requires a live ComfyUI server with the referenced node pack and model
    weights installed. It intentionally has no mock mode: synthetic masks are
    not valid segmentation benchmark results.
    """
    selected_models = list(MODEL_CONFIGS) if model_ids is None else list(model_ids)
    unknown = sorted(set(selected_models) - set(MODEL_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown segmentation model id(s): {', '.join(unknown)}")
    if len(set(selected_models)) != len(selected_models) or not selected_models:
        raise ValueError("Select one or more unique segmentation model ids")
    if boundary_tolerance_px < 0:
        raise ValueError("boundary_tolerance_px must be >= 0")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0")

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    if not ground_truth_dir.is_dir():
        raise FileNotFoundError(f"Ground-truth mask directory not found: {ground_truth_dir}")
    if not workflow_dir.is_dir():
        raise FileNotFoundError(f"Segmentation workflow directory not found: {workflow_dir}")

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No supported input images found in {images_dir}")
    seen_stems: set[str] = set()
    duplicate_stems: set[str] = set()
    for image_path in image_paths:
        normalized_stem = image_path.stem.casefold()
        if normalized_stem in seen_stems:
            duplicate_stems.add(image_path.stem)
        seen_stems.add(normalized_stem)
    if duplicate_stems:
        raise ValueError(
            "Input image stems must be unique for output naming; duplicates: "
            + ", ".join(sorted(duplicate_stems))
        )

    samples: list[tuple[Path, Path]] = []
    for image_path in image_paths:
        candidates = [
            ground_truth_dir / f"{image_path.stem}{suffix}"
            for suffix in (".png", ".jpg", ".jpeg", ".webp")
        ]
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one ground-truth mask for {image_path.name}; "
                f"found {len(matches)} in {ground_truth_dir}"
            )
        ground_truth = load_binary_mask(matches[0])
        if not ground_truth.any():
            raise ValueError(f"Ground-truth mask is empty for {image_path.name}")
        with Image.open(image_path) as source_image:
            expected_shape = (source_image.height, source_image.width)
        if ground_truth.shape != expected_shape:
            raise ValueError(
                f"Ground-truth mask dimensions for {image_path.name} are {ground_truth.shape}; "
                f"expected {expected_shape}"
            )
        samples.append((image_path, matches[0]))

    workflow_paths = {
        model_id: workflow_dir / MODEL_CONFIGS[model_id]["workflow"] for model_id in selected_models
    }
    for model_id, path in workflow_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Workflow for {model_id} is missing: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_root = output_dir / "predictions"
    rows_by_model: dict[str, list[dict[str, Any]]] = {model_id: [] for model_id in selected_models}
    telemetry_warnings: list[str] = []
    server_info: dict[str, Any] = {}

    async with ComfyClient(base_url=comfy_url, mock=False, timeout=timeout_seconds) as client:
        initial_stats = await client.health_check()
        server_info = {
            "comfyui_version": initial_stats.get("system", {}).get("comfyui_version"),
            "devices": [
                {
                    "name": device.get("name"),
                    "type": device.get("type"),
                    "vram_total_bytes": device.get("vram_total"),
                }
                for device in initial_stats.get("devices", [])
            ],
        }

        for image_path, ground_truth_path in samples:
            ground_truth = load_binary_mask(ground_truth_path)
            for model_id in selected_models:
                model_output_dir = prediction_root / model_id
                model_output_dir.mkdir(parents=True, exist_ok=True)
                final_mask_path = model_output_dir / f"{image_path.stem}.png"
                workflow_path = workflow_paths[model_id]
                samples_vram: list[float] = []
                stop_event = asyncio.Event()
                monitor: asyncio.Task[None] | None = None
                baseline: float | None = None
                started = 0.0
                try:
                    baseline_stats = await client.health_check()
                    baseline = _vram_used_mb(baseline_stats)
                    started = time.perf_counter()
                    monitor = asyncio.create_task(_sample_vram(client, stop_event, samples_vram))
                    execution = await client.execute_workflow(
                        workflow_path,
                        input_image_path=image_path,
                        prompt=(
                            "Fashion e-commerce garment segmentation benchmark. "
                            "Preserve the exact product boundary."
                        ),
                        seed=42,
                        output_dir=output_dir / "comfyui-downloads" / model_id / image_path.stem,
                        filename_prefix=f"{model_id}_{image_path.stem}",
                    )
                    elapsed = time.perf_counter() - started
                    if not execution.output_files:
                        raise RuntimeError("ComfyUI workflow completed without a saved mask image")
                    if len(execution.output_files) != 1:
                        raise RuntimeError(
                            f"Expected one mask output, received {len(execution.output_files)}"
                        )
                    generated_path = execution.output_files[0]
                    predicted = load_binary_mask(generated_path)
                    if predicted.shape != ground_truth.shape:
                        raise ValueError(
                            f"Mask size mismatch for {image_path.name}: "
                            f"ground truth {ground_truth.shape}, prediction {predicted.shape}"
                        )
                    shutil.copy2(generated_path, final_mask_path)
                    final_stats = await client.health_check()
                    final_used = _vram_used_mb(final_stats)
                    observed_values = samples_vram + (
                        [final_used] if final_used is not None else []
                    )
                    sampled_delta = (
                        round(max(0.0, max(observed_values) - baseline), 3)
                        if baseline is not None and observed_values
                        else None
                    )
                    rows_by_model[model_id].append(
                        {
                            "sample_id": image_path.stem,
                            "image_path": str(image_path),
                            "ground_truth_mask_path": str(ground_truth_path),
                            "prediction_mask_path": str(final_mask_path),
                            "source_image_sha256": _sha256(image_path),
                            "ground_truth_mask_sha256": _sha256(ground_truth_path),
                            "prediction_mask_sha256": _sha256(final_mask_path),
                            "workflow_hash": execution.workflow_hash,
                            "end_to_end_seconds": round(elapsed, 3),
                            "baseline_vram_used_mb": (
                                round(baseline, 3) if baseline is not None else None
                            ),
                            "observed_vram_used_mb_max": (
                                round(max(observed_values), 3) if observed_values else None
                            ),
                            "sampled_vram_delta_mb": sampled_delta,
                            "metrics": mask_metrics(
                                ground_truth,
                                predicted,
                                boundary_tolerance_px=boundary_tolerance_px,
                            ),
                        }
                    )
                except Exception as exc:
                    logger.exception(
                        "Segmentation benchmark failed: model=%s image=%s",
                        model_id,
                        image_path.name,
                    )
                    rows_by_model[model_id].append(
                        {
                            "sample_id": image_path.stem,
                            "image_path": str(image_path),
                            "ground_truth_mask_path": str(ground_truth_path),
                            "error": str(exc),
                        }
                    )
                finally:
                    stop_event.set()
                    if monitor is not None:
                        try:
                            await monitor
                        except Exception as exc:
                            telemetry_warnings.append(f"{model_id}/{image_path.stem}: {exc}")

    summaries = [
        _summarize_model(model_id, rows_by_model[model_id], expected_samples=len(samples))
        for model_id in selected_models
    ]
    balanced = all(item["balanced"] for item in summaries)
    if balanced:
        ranked = sorted(
            summaries,
            key=lambda item: (
                -(item["mean_iou"] or 0.0),
                -(item["mean_dice"] or 0.0),
                -(item["mean_boundary_f1"] or 0.0),
                item["median_end_to_end_seconds"] or float("inf"),
            ),
        )
        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank

    report = {
        "schema_version": "1.0",
        "dataset": {
            "images_dir": str(images_dir),
            "ground_truth_dir": str(ground_truth_dir),
            "sample_count": len(samples),
            "sample_ids": [image.stem for image, _ in samples],
        },
        "comfyui": server_info,
        "benchmark": {
            "mode": "live_comfyui",
            "mock": False,
            "boundary_tolerance_px": boundary_tolerance_px,
            "comparison_balanced": balanced,
            "ranking_criterion": "mean IoU, then Dice, boundary F1, then median end-to-end runtime",
            "vram_measurement": (
                "sampled system_stats delta from the pre-run baseline; "
                "approximate, not allocator peak"
            ),
            "limitations": [
                "Use the same annotation target and image set for every model.",
                (
                    "BiRefNet is foreground extraction; it is only a garment-mask "
                    "comparator on isolated product images."
                ),
                "Sampled VRAM is approximate and can include other ComfyUI workloads.",
                "Scores describe this dataset and these settings, not universal model quality.",
            ],
            "telemetry_warnings": telemetry_warnings,
        },
        "models": summaries,
        "results": [row for model_id in selected_models for row in rows_by_model[model_id]],
    }
    json_path = output_dir / "segmentation-benchmark.json"
    csv_path = output_dir / "segmentation-benchmark.csv"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "sample_id",
                "model_id",
                "end_to_end_seconds",
                "observed_vram_used_mb_max",
                "sampled_vram_delta_mb",
                "iou",
                "dice",
                "precision",
                "recall",
                "boundary_f1",
                "prediction_mask_path",
                "error",
            ],
        )
        writer.writeheader()
        for model_id in selected_models:
            for row in rows_by_model[model_id]:
                metric_values = row.get("metrics", {})
                writer.writerow(
                    {
                        "sample_id": row["sample_id"],
                        "model_id": model_id,
                        "end_to_end_seconds": row.get("end_to_end_seconds"),
                        "observed_vram_used_mb_max": row.get("observed_vram_used_mb_max"),
                        "sampled_vram_delta_mb": row.get("sampled_vram_delta_mb"),
                        **metric_values,
                        "prediction_mask_path": row.get("prediction_mask_path"),
                        "error": row.get("error"),
                    }
                )
    return report


def write_benchmark_markdown(report: dict[str, Any], output_path: Path) -> Path:
    """Write a compact human-readable benchmark summary."""
    lines = [
        "# Fashion segmentation benchmark",
        "",
        f"Samples: {report['dataset']['sample_count']}",
        f"ComfyUI: {report.get('comfyui', {}).get('comfyui_version') or 'version not reported'}",
        f"Balanced comparison: {report['benchmark']['comparison_balanced']}",
        "",
        "| Model | Samples | Mean IoU | Mean Dice | Boundary F1 | Median s | Sampled VRAM Δ MB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["models"]:
        values = [
            item["display_name"],
            str(item["successful_samples"]),
            str(item["mean_iou"] if item["mean_iou"] is not None else "n/a"),
            str(item["mean_dice"] if item["mean_dice"] is not None else "n/a"),
            str(item["mean_boundary_f1"] if item["mean_boundary_f1"] is not None else "n/a"),
            str(
                item["median_end_to_end_seconds"]
                if item["median_end_to_end_seconds"] is not None
                else "n/a"
            ),
            str(
                item["max_sampled_vram_delta_mb"]
                if item["max_sampled_vram_delta_mb"] is not None
                else "n/a"
            ),
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "## Interpretation", ""])
    if report["benchmark"]["comparison_balanced"]:
        winner = next((item for item in report["models"] if item.get("rank") == 1), None)
        if winner:
            lines.append(f"Highest mean IoU on this dataset: **{winner['display_name']}**.")
    else:
        lines.append("No overall rank is published because one or more model/image runs failed.")
    lines.extend(
        [
            "",
            (
                "These are dataset-specific results. Review the per-sample CSV and masks "
                "before selecting a model."
            ),
            "Sampled VRAM delta is approximate; it is not a GPU allocator peak measurement.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
