"""Black-box unit tests for pipeline.renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline.mm_loader import write_edge_bin_v1
from pipeline.renderer import (
    apply_asinh_midrank_cdf,
    calibrate_asinh_midrank_cdf,
    render_graph_webp,
    render_graph_webp_gpu,
)


def _make_grid_plus_chain() -> tuple[np.ndarray, np.ndarray]:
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

    prev = 24
    for step in range(1, 15):
        nid = n_grid + step - 1
        coords_list.append((4.0 + step * 0.5, 4.0 + step * 0.3))
        edges_list.append((prev, nid))
        prev = nid

    return np.asarray(coords_list, dtype=np.float32), np.asarray(edges_list, dtype=np.uint32)


def test_render_graph_webp_outputs_and_no_temp_files(tmp_path: Path) -> None:
    # Build a synthetic graph with a 2D grid plus a bridge/chain to exercise all 3 layers.
    coords, edges = _make_grid_plus_chain()

    full_path = tmp_path / "out" / "full" / "synth.webp"
    thumb_path = tmp_path / "out" / "thumbs" / "synth.webp"

    stats = render_graph_webp(coords, edges, full_path, thumb_path)

    assert full_path.is_file()
    assert thumb_path.is_file()
    assert stats["full_bytes"] == full_path.stat().st_size > 0
    assert stats["thumb_bytes"] == thumb_path.stat().st_size > 0
    assert stats["active_pixels"] > 0
    assert stats["rare_pixels"] > 0
    assert 0.0 < stats["u_canvas"] < 1.0
    assert stats["backend"].startswith("wgpu-")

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


def test_render_graph_webp_gpu_direct_and_numba_parity(tmp_path: Path) -> None:
    coords, edges = _make_grid_plus_chain()
    bin_path = tmp_path / "synth.bin"
    coords_path = tmp_path / "synth.npy"
    write_edge_bin_v1(bin_path, coords.shape[0], edges)
    np.save(coords_path, coords)

    gpu_full = tmp_path / "gpu_full.webp"
    gpu_thumb = tmp_path / "gpu_thumb.webp"
    numba_full = tmp_path / "numba_full.webp"
    numba_thumb = tmp_path / "numba_thumb.webp"

    gpu_stats = render_graph_webp_gpu(
        bin_path, coords_path, gpu_full, gpu_thumb, size=512, thumb_size=128
    )
    numba_stats = render_graph_webp(
        coords, edges, numba_full, numba_thumb, size=512, thumb_size=128, backend="numba"
    )

    assert gpu_stats["backend"].startswith("wgpu-")
    assert numba_stats["backend"] == "numba-cpu"
    assert gpu_stats["rare_pixels"] > 0 and numba_stats["rare_pixels"] > 0

    with Image.open(gpu_full) as gi, Image.open(numba_full) as ni:
        g_rgb = np.asarray(gi.convert("RGB"), dtype=np.float32)
        n_rgb = np.asarray(ni.convert("RGB"), dtype=np.float32)
    assert g_rgb.shape == (512, 512, 3)
    assert float(np.mean(np.abs(g_rgb - n_rgb))) < 3.0


def test_render_graph_webp_fail_fast_errors(tmp_path: Path) -> None:
    coords, edges = _make_grid_plus_chain()
    with pytest.raises(ValueError, match="Unsupported render backend"):
        render_graph_webp(
            coords, edges, tmp_path / "a.webp", tmp_path / "b.webp", backend="invalid"
        )
    with pytest.raises(FileNotFoundError, match="Rust renderer binary not found"):
        render_graph_webp_gpu(
            tmp_path / "missing.bin",
            tmp_path / "missing.npy",
            tmp_path / "a.webp",
            tmp_path / "b.webp",
            render_bin=tmp_path / "nonexistent_egraph_render",
        )
    with pytest.raises(ValueError, match="thumb_size must be >= 1"):
        render_graph_webp_gpu(
            tmp_path / "missing.bin",
            tmp_path / "missing.npy",
            tmp_path / "a.webp",
            tmp_path / "b.webp",
            thumb_size=0,
        )
    with pytest.raises(ValueError, match="webp_quality must be in 0..=100"):
        render_graph_webp_gpu(
            tmp_path / "missing.bin",
            tmp_path / "missing.npy",
            tmp_path / "a.webp",
            tmp_path / "b.webp",
            webp_quality=150,
        )


def test_calibrate_asinh_midrank_cdf_zero_tail_drop() -> None:
    cap = 1024
    n_active = 2 * cap - 1
    n_low = cap - 1
    n_high = n_active - n_low

    # Construct a 2D field with a low plateau in the first half and a high plateau in the tail.
    active_vals = np.concatenate(
        [
            np.linspace(1.0, 2.0, n_low, dtype=np.float32),
            np.linspace(50.0, 100.0, n_high, dtype=np.float32),
        ]
    )
    field = np.zeros((64, 64), dtype=np.float32)
    field.ravel()[:n_active] = active_vals

    calib = calibrate_asinh_midrank_cdf(field, max_knots=cap)
    assert calib.n_active == n_active
    assert calib.sorted_knots.size == cap
    assert calib.c_max == pytest.approx(100.0)

    active_sorted = np.sort(active_vals)
    xs = np.unique(active_sorted)
    cdf_active = np.searchsorted(active_sorted, xs, side="right") / float(n_active)
    cdf_knots = np.searchsorted(calib.sorted_knots, xs, side="right") / float(cap)
    ks_err = float(np.max(np.abs(cdf_knots - cdf_active)))
    assert ks_err < 2.0 / float(cap)

    # Verify the tone-mapped mid-rank CDF differentiates the tail plateau rather than saturating.
    mapped = apply_asinh_midrank_cdf(field, calib)
    tail_vals = mapped.ravel()[n_low:n_active]
    assert float(tail_vals[0]) < 0.75
    assert float(tail_vals[-1]) == pytest.approx(1.0, abs=1e-3)
