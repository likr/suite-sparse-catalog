"""Black-box unit tests for pipeline.dinov2 (strict=True load on MPS + D4 invariance)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from pipeline.dinov2 import extract_d4_embedding, get_mps_device, load_dinov2_vits14

WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "work" / "cache" / "dinov2_vits14_pretrain.pth"


def _make_asymmetric_test_image(size: int = 256) -> Image.Image:
    img = Image.new("RGB", (size, size), (11, 15, 23))
    draw = ImageDraw.Draw(img)
    draw.line([(24, 32), (180, 72), (210, 220)], fill=(235, 190, 95), width=4)
    draw.ellipse([(45, 140), (115, 210)], outline=(90, 210, 240), width=3)
    draw.rectangle([(150, 30), (220, 90)], fill=(170, 95, 220))
    return img


def test_dinov2_strict_mps_and_d4_invariance() -> None:
    assert torch.backends.mps.is_available(), "Apple Silicon MPS must be available"
    assert WEIGHTS_PATH.is_file(), f"Cached weights missing: {WEIGHTS_PATH}"

    device = get_mps_device()
    model = load_dinov2_vits14(WEIGHTS_PATH, device)

    img = _make_asymmetric_test_image(256)
    img_rot90 = img.rotate(90)
    img_flip = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    emb = extract_d4_embedding(model, img, device)
    emb_rot90 = extract_d4_embedding(model, img_rot90, device)
    emb_flip = extract_d4_embedding(model, img_flip, device)

    for vec in (emb, emb_rot90, emb_flip):
        assert vec.shape == (384,)
        assert vec.dtype == np.float32
        assert np.all(np.isfinite(vec))
        assert np.isclose(float(np.linalg.norm(vec)), 1.0, atol=1e-5)

    cos_rot90 = float(np.dot(emb, emb_rot90))
    cos_flip = float(np.dot(emb, emb_flip))
    assert cos_rot90 > 0.9999, f"Expected D4 rot90 cosine > 0.9999, got {cos_rot90}"
    assert cos_flip > 0.9999, f"Expected D4 flip cosine > 0.9999, got {cos_flip}"
