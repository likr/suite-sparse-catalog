"""Black-box unit tests for pipeline.renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.renderer import render_graph_webp


def test_render_graph_webp_outputs_and_no_temp_files(tmp_path: Path) -> None:
    # Build a synthetic graph with a 2D grid plus a bridge/chain to exercise all 3 layers.
    n_grid = 25
    coords_list: list[tuple[float, float]] = []
    edges_list: list[tuple[int, int]] = []

    for r in range(5):
        for c in range(5):
            coords_list.append((float(c), float(r)))
            idx = r * 5 + c
            if c + 1 < 5:
                edges_list.append((idx, idx + 1))
            if r + 1 < 5:
                edges_list.append((idx, idx + 5))

    # Add a bridge + long chain tail (rare structure).
    prev = 24
    for step in range(1, 15):
        nid = n_grid + step - 1
        coords_list.append((4.0 + step * 0.5, 4.0 + step * 0.3))
        edges_list.append((prev, nid))
        prev = nid

    coords = np.asarray(coords_list, dtype=np.float32)
    edges = np.asarray(edges_list, dtype=np.uint32)

    full_path = tmp_path / "out" / "full" / "synth.webp"
    thumb_path = tmp_path / "out" / "thumbs" / "synth.webp"

    stats = render_graph_webp(coords, edges, full_path, thumb_path)

    assert full_path.is_file()
    assert thumb_path.is_file()
    assert stats["full_bytes"] == full_path.stat().st_size > 0
    assert stats["thumb_bytes"] == thumb_path.stat().st_size > 0
    assert stats["active_pixels"] > 0
    assert 0.0 < stats["u_canvas"] < 1.0

    # Verify zero intermediate .npz / .png / .tmp artifacts anywhere in tmp_path.
    all_files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert set(all_files) == {full_path, thumb_path}
    assert not any(p.suffix in {".npz", ".png", ".tmp"} for p in all_files)

    with Image.open(full_path) as full_img:
        assert full_img.format == "WEBP"
        assert full_img.size == (2048, 2048)
        full_rgb = np.asarray(full_img.convert("RGB"), dtype=np.int16)

    with Image.open(thumb_path) as thumb_img:
        assert thumb_img.format == "WEBP"
        assert thumb_img.size == (256, 256)
        thumb_rgb = np.asarray(thumb_img.convert("RGB"), dtype=np.int16)

    # Corner background pixels must match #0b0f17 = (11, 15, 23) within WebP compression tolerance.
    bg = np.array([11, 15, 23], dtype=np.int16)
    corner = full_rgb[0:16, 0:16]
    assert np.max(np.abs(corner - bg)) <= 4

    # Must have non-empty foreground pixels well above background.
    fg_dist = np.max(np.abs(full_rgb - bg), axis=-1)
    assert int(np.sum(fg_dist > 20)) > 500

    thumb_fg_dist = np.max(np.abs(thumb_rgb - bg), axis=-1)
    assert int(np.sum(thumb_fg_dist > 20)) > 20
