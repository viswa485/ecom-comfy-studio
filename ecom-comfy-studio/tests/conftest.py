"""Shared pytest fixtures for ecom-comfy-studio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def workflows_dir() -> Path:
    return REPO_ROOT / "workflows"


@pytest.fixture
def sample_studio_image(tmp_path: Path) -> Path:
    """Create a deterministic 640x800 studio garment image on an off-white backdrop."""
    w, h = 640, 800
    arr = np.full((h, w, 3), (242, 240, 236), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Garment torso/skirt block with distinct textured details
    draw.polygon(
        [(200, 160), (440, 160), (490, 340), (450, 680), (190, 680), (150, 340)],
        fill=(180, 52, 64),
    )
    draw.rectangle((295, 160, 345, 680), outline=(120, 28, 38), width=4)
    draw.polygon([(250, 160), (320, 250), (390, 160)], fill=(120, 28, 38))

    px = np.asarray(img, dtype=np.int16)
    rng = np.random.default_rng(12345)
    tex = rng.integers(-8, 9, size=(h, w, 1), dtype=np.int16)
    garment_mask = np.any(px != np.array([242, 240, 236]), axis=2, keepdims=True)
    px = np.where(garment_mask, np.clip(px + tex, 0, 255), px).astype(np.uint8)

    out_path = tmp_path / "studio_garment.png"
    Image.fromarray(px, mode="RGB").save(out_path, format="PNG")
    return out_path
