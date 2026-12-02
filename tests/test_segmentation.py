"""Tests for garment mask metrics, refinement, and benchmark workflow contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ecom_comfy.segmentation import (
    MODEL_CONFIGS,
    load_binary_mask,
    mask_metrics,
    refine_mask_array,
    refine_mask_file,
    run_live_segmentation_benchmark,
    write_benchmark_markdown,
)


def test_mask_metrics_perfect_prediction() -> None:
    truth = np.zeros((64, 64), dtype=np.uint8)
    truth[12:52, 18:46] = 255
    metrics = mask_metrics(truth, truth.copy())
    assert metrics == {
        "iou": 1.0,
        "dice": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "boundary_f1": 1.0,
    }


def test_mask_metrics_penalizes_false_positive_and_false_negative() -> None:
    truth = np.zeros((64, 64), dtype=np.uint8)
    prediction = np.zeros_like(truth)
    truth[10:40, 10:40] = 255
    prediction[10:40, 20:50] = 255
    metrics = mask_metrics(truth, prediction, boundary_tolerance_px=2)
    assert 0.0 < metrics["iou"] < 1.0
    assert 0.0 < metrics["dice"] < 1.0
    assert metrics["precision"] < 1.0
    assert metrics["recall"] < 1.0
    assert 0.0 <= metrics["boundary_f1"] <= 1.0


def test_mask_metrics_rejects_mismatched_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions differ"):
        mask_metrics(np.zeros((10, 10), dtype=bool), np.zeros((9, 10), dtype=bool))


def test_refinement_removes_speckles_and_fills_small_holes() -> None:
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[10:70, 10:70] = 255
    mask[30:32, 30:32] = 0
    mask[2:4, 2:4] = 255
    refined = refine_mask_array(
        mask,
        min_component_area=16,
        max_hole_area=8,
        close_kernel_size=0,
    )
    assert refined[3, 3] == 0
    assert refined[30, 30] == 255
    assert refined[20, 20] == 255


def test_refinement_validates_kernel_size_and_preserves_binary_output() -> None:
    with pytest.raises(ValueError, match="must be odd"):
        refine_mask_array(np.zeros((12, 12), dtype=np.uint8), open_kernel_size=4)
    output = refine_mask_array(np.eye(12, dtype=np.uint8) * 255, close_kernel_size=0)
    assert output.dtype == np.uint8
    assert set(np.unique(output)).issubset({0, 255})


def test_refine_mask_file_writes_readable_png(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    output = tmp_path / "refined" / "mask.png"
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[4:16, 5:25] = 255
    Image.fromarray(mask, mode="L").save(source)
    refine_mask_file(source, output, close_kernel_size=0)
    assert output.is_file()
    assert load_binary_mask(output).shape == (20, 30)


def test_live_workflow_contracts_match_upstream_node_classes(repo_root: Path) -> None:
    workflow_dir = repo_root / "workflows" / "segmentation"
    for model_id, config in MODEL_CONFIGS.items():
        workflow_path = workflow_dir / config["workflow"]
        workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        node_types = {node["class_type"] for node in workflow.values()}
        assert config["node_class"] in node_types
        assert "SaveImage" in node_types
        segmentation_nodes = [
            node for node in workflow.values() if node["class_type"] == config["node_class"]
        ]
        assert len(segmentation_nodes) == 1
        segmentation_node = segmentation_nodes[0]
        if model_id == "birefnet":
            assert segmentation_node["inputs"]["image"] == ["1", 0]
            assert segmentation_node["inputs"]["model"] == "BiRefNet-general"
        else:
            assert segmentation_node["inputs"]["images"] == ["1", 0]
        save_nodes = [node for node in workflow.values() if node["class_type"] == "SaveImage"]
        assert len(save_nodes) == 1
        assert save_nodes[0]["inputs"]["images"] == ["2", 2]


def test_benchmark_report_markdown_handles_no_winner(tmp_path: Path) -> None:
    report = {
        "dataset": {"sample_count": 1},
        "comfyui": {},
        "benchmark": {"comparison_balanced": False},
        "models": [
            {
                "display_name": "Example",
                "successful_samples": 0,
                "mean_iou": None,
                "mean_dice": None,
                "mean_boundary_f1": None,
                "median_end_to_end_seconds": None,
                "max_sampled_vram_delta_mb": None,
            }
        ],
    }
    path = write_benchmark_markdown(report, tmp_path / "report.md")
    assert path.is_file()
    assert "No overall rank" in path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_benchmark_preflight_rejects_empty_ground_truth_before_server_call(
    repo_root: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    images_dir = tmp_path / "images"
    ground_truth_dir = tmp_path / "ground-truth"
    images_dir.mkdir()
    ground_truth_dir.mkdir()
    image_path = images_dir / "SKU-EMPTY.png"
    image_path.write_bytes(sample_studio_image.read_bytes())
    with Image.open(image_path) as source:
        empty_mask = np.zeros((source.height, source.width), dtype=np.uint8)
    Image.fromarray(empty_mask, mode="L").save(ground_truth_dir / "SKU-EMPTY.png")

    with pytest.raises(ValueError, match="Ground-truth mask is empty"):
        await run_live_segmentation_benchmark(
            images_dir=images_dir,
            ground_truth_dir=ground_truth_dir,
            workflow_dir=repo_root / "workflows" / "segmentation",
            output_dir=tmp_path / "benchmark",
            model_ids=["birefnet"],
        )


@pytest.mark.asyncio
async def test_benchmark_preflight_rejects_case_insensitive_stem_collisions(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    images_dir = tmp_path / "images"
    ground_truth_dir = tmp_path / "ground-truth"
    images_dir.mkdir()
    ground_truth_dir.mkdir()
    (tmp_path / "workflows").mkdir()
    (images_dir / "SKU-Case.png").write_bytes(sample_studio_image.read_bytes())
    (images_dir / "sku-case.jpg").write_bytes(sample_studio_image.read_bytes())

    with pytest.raises(ValueError, match="stems must be unique"):
        await run_live_segmentation_benchmark(
            images_dir=images_dir,
            ground_truth_dir=ground_truth_dir,
            workflow_dir=tmp_path / "workflows",
            output_dir=tmp_path / "benchmark",
            model_ids=["birefnet"],
        )
