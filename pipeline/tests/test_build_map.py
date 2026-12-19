"""Unit and live-catalog balance tests for pipeline.build_map."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline.build_map import (
    BG_RGB,
    REPO_ROOT,
    UMAP_MIN_DIST,
    UMAP_N_NEIGHBORS,
    balance_asymmetric_tails,
    build_catalog_payload,
    build_sprite_atlas_tier_from_paths,
    collect_catalog_records,
    compress_radial_outliers,
    compute_umap_layout,
    normalize_aspect_preserving,
    relax_box_overlaps,
)
from pipeline.ssstats import MatrixEntry
from pipeline.tests.test_catalog_schema import validate_catalog_data


def test_compress_radial_outliers_pulls_distant_island_without_perturbing_bulk() -> None:
    rng = np.random.default_rng(123)
    bulk = rng.normal(loc=[20.0, 5.0], scale=[2.0, 2.0], size=(324, 2))
    outliers = np.array(
        [
            [-6.4, 12.0],
            [-6.3, 12.1],
            [-6.2, 12.15],
            [-6.1, 12.2],
            [-6.0, 12.25],
            [-5.9, 12.3],
        ],
        dtype=np.float64,
    )
    coords = np.vstack([bulk, outliers])
    med = np.median(coords, axis=0)
    orig_r = np.hypot(coords[:, 0] - med[0], coords[:, 1] - med[1])
    q25, q75 = np.percentile(orig_r, [25.0, 75.0])
    fence = float(q75) + 2.0 * max(float(q75 - q25), float(q75) * 0.1)

    tamed = compress_radial_outliers(coords)
    new_r = np.hypot(tamed[:, 0] - med[0], tamed[:, 1] - med[1])

    bulk_inside = orig_r <= fence
    assert np.allclose(tamed[bulk_inside], coords[bulk_inside], atol=1e-12)

    # Distant outliers are pulled significantly closer while preserving direction and radial order
    assert float(new_r[324:].max()) < float(orig_r[324:].min()) * 0.5
    orig_order = np.argsort(orig_r[324:])
    new_order = np.argsort(new_r[324:])
    assert np.array_equal(orig_order, new_order)

    orig_angles = np.arctan2(coords[324:, 1] - med[1], coords[324:, 0] - med[0])
    new_angles = np.arctan2(tamed[324:, 1] - med[1], tamed[324:, 0] - med[0])
    assert np.allclose(orig_angles, new_angles, atol=1e-12)


def test_compress_radial_outliers_handles_degenerate_and_small_inputs() -> None:
    empty = np.empty((0, 2), dtype=np.float64)
    assert compress_radial_outliers(empty).shape == (0, 2)

    tiny = np.array([[0.0, 0.0], [100.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    assert np.allclose(compress_radial_outliers(tiny), tiny)

    # Collapsed core (80% identical points at origin, 20% away): must not crush non-zero points
    collapsed = np.zeros((20, 2), dtype=np.float64)
    collapsed[16:] = [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 2.0]]
    assert np.allclose(compress_radial_outliers(collapsed), collapsed)

    # Exact circle (iqr == 0, q75 > 0): must remain untouched
    theta = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    assert np.allclose(compress_radial_outliers(circle), circle)

    # Scale invariance across tiny coordinate magnitudes (e.g. 1e-10, where q75 > 1e-12)
    rng = np.random.default_rng(99)
    unit_pts = np.vstack([rng.normal(size=(20, 2)), [[100.0, 0.0]]])
    tiny_scale = 1e-10
    unit_out = compress_radial_outliers(unit_pts)
    tiny_out = compress_radial_outliers(unit_pts * tiny_scale)
    assert np.allclose(tiny_out / tiny_scale, unit_out, rtol=1e-9, atol=1e-9)

    with pytest.raises(ValueError, match="fence_iqr"):
        compress_radial_outliers(unit_pts, fence_iqr=-1.0)
    with pytest.raises(ValueError, match="fence_iqr"):
        compress_radial_outliers(unit_pts, fence_iqr=float("nan"))
    with pytest.raises(ValueError, match="excess_scale"):
        compress_radial_outliers(unit_pts, excess_scale=0.0)
    with pytest.raises(ValueError, match="excess_scale"):
        compress_radial_outliers(unit_pts, excess_scale=float("inf"))


def test_balance_asymmetric_tails_centers_skewed_distribution_and_handles_edge_cases() -> None:
    empty = np.empty((0, 2), dtype=np.float64)
    assert balance_asymmetric_tails(empty).shape == (0, 2)

    tiny = np.array([[0.0, 0.0], [100.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    assert np.allclose(balance_asymmetric_tails(tiny), tiny)

    # Degenerate collinear line (no spread on x)
    collinear = np.column_stack([np.ones(20), np.linspace(-5.0, 15.0, 20)])
    bal_col = balance_asymmetric_tails(collinear)
    assert np.all(np.isfinite(bal_col))
    assert np.allclose(bal_col[:, 0], 0.0)

    # Strongly asymmetric left/lower outlier tail + bulk
    rng = np.random.default_rng(7)
    bulk = rng.normal(loc=[5.0, 11.0], scale=[2.5, 2.0], size=(2800, 2))
    tail = rng.normal(loc=[-25.0, -6.0], scale=[2.0, 1.5], size=(72, 2))
    coords = np.vstack([bulk, tail])

    tamed = compress_radial_outliers(coords)
    balanced = balance_asymmetric_tails(tamed)
    norm = normalize_aspect_preserving(balanced, low=0.08, high=0.92, max_aspect_squeeze=1.15)
    assert np.all(np.isfinite(norm))
    assert abs(float(np.median(norm[:, 0])) - 0.5) < 0.05
    assert abs(float(np.median(norm[:, 1])) - 0.5) < 0.05

    with pytest.raises(ValueError, match="bulk_percentile"):
        balance_asymmetric_tails(coords, bulk_percentile=100.0)
    with pytest.raises(ValueError, match="tail_cap_mult"):
        balance_asymmetric_tails(coords, tail_cap_mult=1.0)


def test_normalize_aspect_preserving_edge_cases_and_aspect_easing() -> None:
    assert normalize_aspect_preserving(np.empty((0, 2), dtype=np.float64)).shape == (0, 2)

    single = normalize_aspect_preserving(np.array([[3.5, -2.0]]), low=0.1, high=0.9)
    assert np.allclose(single, [[0.5, 0.5]])

    identical = normalize_aspect_preserving(np.ones((5, 2)), low=0.2, high=0.6)
    assert np.allclose(identical, np.full((5, 2), 0.4))

    # Collinear vertical line (span_x == 0, span_y > 0) must stay finite without divide-by-zero
    vertical = np.array([[2.0, 0.0], [2.0, 5.0], [2.0, 10.0]], dtype=np.float64)
    norm_v = normalize_aspect_preserving(vertical, low=0.1, high=0.9, max_aspect_squeeze=1.15)
    assert np.all(np.isfinite(norm_v))
    assert np.allclose(norm_v[:, 0], 0.5)
    assert math.isclose(float(norm_v[:, 1].min()), 0.1, abs_tol=1e-12)
    assert math.isclose(float(norm_v[:, 1].max()), 0.9, abs_tol=1e-12)

    # Tall rectangle with aspect 1:2 eased by at most 1.15x
    rect = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]], dtype=np.float64)
    strict = normalize_aspect_preserving(rect, low=0.1, high=0.9, max_aspect_squeeze=1.0)
    eased = normalize_aspect_preserving(rect, low=0.1, high=0.9, max_aspect_squeeze=1.15)
    assert math.isclose(float(np.ptp(strict[:, 0])), 0.4, abs_tol=1e-12)
    assert math.isclose(float(np.ptp(eased[:, 0])), 0.4 * 1.15, abs_tol=1e-12)
    assert math.isclose(float(np.ptp(eased[:, 1])), 0.8, abs_tol=1e-12)

    with pytest.raises(ValueError, match="max_aspect_squeeze"):
        normalize_aspect_preserving(rect, max_aspect_squeeze=0.9)
    with pytest.raises(ValueError, match="max_aspect_squeeze"):
        normalize_aspect_preserving(rect, max_aspect_squeeze=float("nan"))
    with pytest.raises(ValueError, match="max_aspect_squeeze"):
        normalize_aspect_preserving(rect, max_aspect_squeeze=float("inf"))
    with pytest.raises(ValueError, match="low"):
        normalize_aspect_preserving(rect, low=0.9, high=0.1)
    with pytest.raises(ValueError, match="low"):
        normalize_aspect_preserving(rect, low=float("nan"), high=0.9)


def test_relax_box_overlaps_edge_cases_determinism_and_centering() -> None:
    assert relax_box_overlaps(np.empty((0, 2), dtype=np.float64)).shape == (0, 2)

    one = relax_box_overlaps(np.array([[1.5, -0.5]]), clamp_low=0.05, clamp_high=0.95)
    assert np.allclose(one, [[0.95, 0.05]])

    # Identical points must separate deterministically and center cleanly
    dup = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    rel_a = relax_box_overlaps(dup, clamp_low=0.03, clamp_high=0.97)
    rel_b = relax_box_overlaps(dup, clamp_low=0.03, clamp_high=0.97)
    assert np.array_equal(rel_a, rel_b)
    assert max(abs(rel_a[1, 0] - rel_a[0, 0]), abs(rel_a[1, 1] - rel_a[0, 1])) >= 0.0549
    assert np.allclose(rel_a.mean(axis=0), [0.5, 0.5], atol=1e-9)

    # Off-center asymmetric clamp range respects custom midpoint
    asym = relax_box_overlaps(np.array([[0.2, 0.2], [0.21, 0.2]]), clamp_low=0.1, clamp_high=0.7)
    assert np.all((asym >= 0.1) & (asym <= 0.7))
    bbox_center = 0.5 * (asym.min(axis=0) + asym.max(axis=0))
    assert np.allclose(bbox_center, [0.4, 0.4], atol=1e-9)

    with pytest.raises(ValueError, match="clamp_low"):
        relax_box_overlaps(dup, clamp_low=0.8, clamp_high=0.2)
    with pytest.raises(ValueError, match="clamp_low"):
        relax_box_overlaps(dup, clamp_low=float("nan"), clamp_high=0.9)
    with pytest.raises(ValueError, match="iterations"):
        relax_box_overlaps(dup, iterations=-1)
    with pytest.raises(ValueError, match="damping"):
        relax_box_overlaps(dup, damping=0.0)
    with pytest.raises(ValueError, match="damping"):
        relax_box_overlaps(dup, damping=-0.5)

    # Worst-case 330 coincident points must separate with zero overlaps at CanvasMap tile size
    coincident = np.full((330, 2), 0.5, dtype=np.float64)
    spread = relax_box_overlaps(coincident, clamp_low=0.03, clamp_high=0.97)
    assert np.all((spread >= 0.03) & (spread <= 0.97))
    web_tile = min(0.052, 0.72 / math.sqrt(330))
    ti, tj = np.triu_indices(330, k=1)
    ov = int(np.sum((np.abs(spread[tj, 0] - spread[ti, 0]) < web_tile) & (np.abs(spread[tj, 1] - spread[ti, 1]) < web_tile)))
    assert ov == 0, f"Expected 0 web-tile overlaps for 330 coincident points, found {ov}"


def test_compute_umap_layout_small_n_and_determinism() -> None:
    empty_coords, empty_eff = compute_umap_layout(np.empty((0, 16), dtype=np.float32))
    assert empty_coords.shape == (0, 2)
    assert empty_eff == 0

    with pytest.raises(ValueError, match="2D"):
        compute_umap_layout(np.zeros((16,), dtype=np.float32))

    rng = np.random.default_rng(7)
    for k in (1, 2, 3, 12):
        embs = rng.normal(size=(k, 16)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        coords_a, eff_a = compute_umap_layout(embs)
        coords_b, eff_b = compute_umap_layout(embs)
        assert coords_a.shape == (k, 2)
        assert np.all(np.isfinite(coords_a))
        assert np.all((coords_a >= 0.03) & (coords_a <= 0.97))
        assert eff_a == eff_b == min(UMAP_N_NEIGHBORS, max(2, k - 1))
        assert np.allclose(coords_a, coords_b, atol=1e-12)


def test_compute_umap_layout_handles_dense_clique_without_overlaps() -> None:
    rng = np.random.default_rng(0)
    bulk = rng.normal(size=(300, 32)).astype(np.float32)
    clique = np.tile(np.eye(1, 32, 0, dtype=np.float32), (20, 1)) + rng.normal(
        0.0, 1e-3, (20, 32)
    ).astype(np.float32)
    embs = np.vstack([bulk, clique])
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    coords, eff = compute_umap_layout(embs)
    assert coords.shape == (320, 2)
    assert eff == UMAP_N_NEIGHBORS
    assert np.all((coords >= 0.03) & (coords <= 0.97))

    web_tile = min(0.052, 0.72 / math.sqrt(320))
    ti, tj = np.triu_indices(320, k=1)
    dx = np.abs(coords[tj, 0] - coords[ti, 0])
    dy = np.abs(coords[tj, 1] - coords[ti, 1])
    assert int(np.sum((dx < web_tile) & (dy < web_tile))) == 0


def test_compute_umap_layout_umap_05x_signature_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_kwargs: dict[str, object] = {}

    class LegacyUMAP:
        def __init__(
            self,
            n_neighbors: int = 15,
            min_dist: float = 0.1,
            metric: str = "euclidean",
            init: str = "spectral",
            random_state: int | None = None,
            n_jobs: int = -1,
        ) -> None:
            seen_kwargs.update(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                metric=metric,
                init=init,
                random_state=random_state,
                n_jobs=n_jobs,
            )

        def fit_transform(self, x: np.ndarray) -> np.ndarray:
            idx = np.arange(x.shape[0], dtype=np.float64)
            return np.stack([np.cos(idx), np.sin(idx)], axis=1)

    monkeypatch.setattr("pipeline.build_map.umap.UMAP", LegacyUMAP)
    embs = np.eye(6, dtype=np.float32)
    coords, eff = compute_umap_layout(embs)
    assert coords.shape == (6, 2)
    assert eff == 5
    assert "compatibility_layout" not in seen_kwargs
    assert seen_kwargs["n_jobs"] == 1


def test_import_umap_before_build_map_does_not_crash_numba() -> None:
    script = (
        "import umap, numpy as np\n"
        "from pipeline.build_map import compute_umap_layout\n"
        "rng = np.random.default_rng(0)\n"
        "embs = rng.normal(size=(16, 8)).astype(np.float32)\n"
        "embs /= np.linalg.norm(embs, axis=1, keepdims=True)\n"
        "coords, _ = compute_umap_layout(embs)\n"
        "assert coords.shape == (16, 2)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_live_catalog_map_view_balance_and_non_overlap() -> None:
    catalog_path = REPO_ROOT / "web" / "public" / "data" / "catalog.json"
    if not catalog_path.is_file():
        pytest.skip("web/public/data/catalog.json not yet generated")

    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    summary = data["summary"]
    matrices = data["matrices"]
    k = len(matrices)
    assert k >= 330
    assert summary["umapParams"]["nNeighbors"] == UMAP_N_NEIGHBORS
    assert summary["umapParams"]["minDist"] == UMAP_MIN_DIST

    coords = np.array([[m["umap"]["x"], m["umap"]["y"]] for m in matrices], dtype=np.float64)
    xs, ys = coords[:, 0], coords[:, 1]

    # Centered and balanced distribution (no single-sided skew)
    assert abs(float(xs.mean()) - 0.5) < 0.05
    assert abs(float(ys.mean()) - 0.5) < 0.05
    assert abs(float(np.median(xs)) - 0.5) < 0.05
    assert abs(float(np.median(ys)) - 0.5) < 0.05

    cx = 0.5 * float(xs.min() + xs.max())
    cy = 0.5 * float(ys.min() + ys.max())
    quadrants = [
        int(np.sum((xs < cx) & (ys < cy))),
        int(np.sum((xs >= cx) & (ys < cy))),
        int(np.sum((xs < cx) & (ys >= cy))),
        int(np.sum((xs >= cx) & (ys >= cy))),
    ]
    assert min(quadrants) >= int(0.15 * k), f"Skewed quadrant counts: {quadrants}"

    # No flat wall pile-up along any boundary
    edge_limit = max(10, int(0.03 * k))
    assert int(np.sum(xs <= 0.035)) <= edge_limit
    assert int(np.sum(xs >= 0.965)) <= edge_limit
    assert int(np.sum(ys <= 0.035)) <= edge_limit
    assert int(np.sum(ys >= 0.965)) <= edge_limit

    # Zero tile overlaps at the web CanvasMap tile size: min(0.052, 0.72 / sqrt(k))
    web_tile_size = min(0.052, 0.72 / math.sqrt(k))
    tri_i, tri_j = np.triu_indices(k, k=1)
    dx = np.abs(xs[tri_j] - xs[tri_i])
    dy = np.abs(ys[tri_j] - ys[tri_i])
    overlaps = int(np.sum((dx < web_tile_size) & (dy < web_tile_size)))
    assert overlaps == 0, f"Expected 0 tile overlaps at web tile size {web_tile_size:.5f}, found {overlaps}"


def test_relax_box_overlaps_scale_2872_non_overlap() -> None:
    k_count = 2872
    rng = np.random.default_rng(42)
    bulk = rng.normal(loc=[4.8, 11.2], scale=[3.0, 2.6], size=(k_count - 120, 2))
    tail = rng.normal(loc=[-22.0, -5.0], scale=[2.5, 1.5], size=(120, 2))
    raw = np.vstack([bulk, tail])

    tamed = compress_radial_outliers(raw)
    balanced = balance_asymmetric_tails(tamed)
    pts = normalize_aspect_preserving(balanced, low=0.08, high=0.92, max_aspect_squeeze=1.15)

    relaxed = relax_box_overlaps(
        pts,
        iterations=3000,
        damping=0.50,
        clamp_low=0.03,
        clamp_high=0.97,
    )
    assert relaxed.shape == (k_count, 2)
    assert np.all(np.isfinite(relaxed))
    assert np.all((relaxed >= 0.03) & (relaxed <= 0.97))

    xs, ys = relaxed[:, 0], relaxed[:, 1]
    assert abs(float(xs.mean()) - 0.5) < 0.05
    assert abs(float(ys.mean()) - 0.5) < 0.05
    assert abs(float(np.median(xs)) - 0.5) < 0.05
    assert abs(float(np.median(ys)) - 0.5) < 0.05
    cx = 0.5 * float(xs.min() + xs.max())
    cy = 0.5 * float(ys.min() + ys.max())
    quadrants = [
        int(np.sum((xs < cx) & (ys < cy))),
        int(np.sum((xs >= cx) & (ys < cy))),
        int(np.sum((xs < cx) & (ys >= cy))),
        int(np.sum((xs >= cx) & (ys >= cy))),
    ]
    assert min(quadrants) >= int(0.15 * k_count)

    web_tile = min(0.052, 0.72 / math.sqrt(k_count))
    ti, tj = np.triu_indices(k_count, k=1)
    dx = np.abs(xs[tj] - xs[ti])
    dy = np.abs(ys[tj] - ys[ti])
    overlaps = int(np.sum((dx < web_tile) & (dy < web_tile)))
    assert overlaps == 0, f"Expected 0 tile overlaps at K={k_count}, found {overlaps}"


def test_collect_catalog_records_and_build_payload_mixed_deg_tether_and_multilevel(
    tmp_path: Path,
) -> None:
    telemetry_dir = tmp_path / "telemetry"
    thumbs_dir = tmp_path / "thumbs"
    full_dir = tmp_path / "full"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    entries = [
        MatrixEntry(
            group="HB",
            name="bcsstk01",
            nrows=48,
            ncols=48,
            nnz=400,
            is_real=1,
            is_binary=0,
            is_2d3d=1,
            is_spd=1,
            pattern_symmetry=1.0,
            numeric_symmetry=1.0,
            kind="structural problem",
            pattern_entries=400,
        ),
        MatrixEntry(
            group="Pajek",
            name="Cities",
            nrows=55,
            ncols=46,
            nnz=1342,
            is_real=1,
            is_binary=0,
            is_2d3d=0,
            is_spd=0,
            pattern_symmetry=0.0,
            numeric_symmetry=0.0,
            kind="bipartite graph",
            pattern_entries=1342,
        ),
        MatrixEntry(
            group="MAWI",
            name="mawi_large",
            nrows=68_863_315,
            ncols=68_863_315,
            nnz=143_414_960,
            is_real=1,
            is_binary=1,
            is_2d3d=0,
            is_spd=0,
            pattern_symmetry=1.0,
            numeric_symmetry=1.0,
            kind="undirected graph",
            pattern_entries=143_414_960,
        ),
    ]

    latest_manifest = {}
    tel_configs = [
        ("DegTether", "Metal", "InCore", 48, 176),
        ("deg-tether", "Metal", "in-core", 101, 1342),
        ("Multilevel", "Metal", "OutOfCore", 68_863_315, 71_707_480),
    ]
    for entry, (method, backend, residency, v_lcc, e_lcc) in zip(entries, tel_configs, strict=True):
        latest_manifest[entry.id] = {
            "id": entry.id,
            "status": "ok",
            "raw_components": 1,
        }
        Image.new("RGB", (16, 16), (11, 15, 23)).save(thumbs_dir / f"{entry.slug}.webp", format="WEBP")
        Image.new("RGB", (16, 16), (11, 15, 23)).save(full_dir / f"{entry.slug}.webp", format="WEBP")
        (telemetry_dir / f"{entry.slug}.json").write_text(
            json.dumps(
                {
                    "num_nodes": v_lcc,
                    "num_edges": e_lcc,
                    "opt_ms": 100.0,
                    "prep_ms": 15.0,
                    "total_ms": 120.0,
                    "peak_host_prep_bytes": 1048576,
                    "metal_allocated_bytes": 524288,
                    "effective_config": {
                        "method": method,
                        "backend": backend,
                        "residency": residency,
                    },
                }
            ),
            encoding="utf-8",
        )

    rendered, skipped, failed = collect_catalog_records(
        entries,
        latest_manifest,
        telemetry_dir=telemetry_dir,
        thumbs_dir=thumbs_dir,
        full_dir=full_dir,
    )
    assert len(rendered) == 3
    assert skipped == []
    assert failed == 0

    umap_coords = np.array([[0.2, 0.3], [0.5, 0.5], [0.8, 0.7]], dtype=np.float64)
    grid_positions = [(0, 0), (1, 0), (0, 1)]
    top_similar = [
        [{"id": "Pajek/Cities", "score": 0.9}, {"id": "MAWI/mawi_large", "score": 0.4}],
        [{"id": "HB/bcsstk01", "score": 0.9}, {"id": "MAWI/mawi_large", "score": 0.5}],
        [{"id": "Pajek/Cities", "score": 0.5}, {"id": "HB/bcsstk01", "score": 0.4}],
    ]

    mixed_payload = build_catalog_payload(
        ssstats_entries=entries,
        rendered=rendered,
        skipped=skipped,
        failed_count=failed,
        umap_coords=umap_coords,
        eff_neighbors=2,
        grid_positions=grid_positions,
        grid_cols=2,
        grid_rows=2,
        atlas_cols=2,
        atlas_rows=2,
        top_similar=top_similar,
    )
    validate_catalog_data(mixed_payload, web_public_dir=None, require_expanded_fields=True)
    assert mixed_payload["matrices"][0]["isBipartite"] is False
    assert mixed_payload["matrices"][0]["layout"]["residency"] == "InCore"
    assert mixed_payload["matrices"][1]["isBipartite"] is True
    assert mixed_payload["matrices"][1]["layout"]["residency"] == "InCore"
    assert mixed_payload["matrices"][2]["layout"]["method"] == "Multilevel"
    assert mixed_payload["matrices"][2]["layout"]["residency"] == "OutOfCore"
    assert "Multilevel" in mixed_payload["summary"]["method"]

    # DegTether-only payload keeps DegTether-only summary method
    dt_only_payload = build_catalog_payload(
        ssstats_entries=entries[:2],
        rendered=rendered[:2],
        skipped=[],
        failed_count=0,
        umap_coords=umap_coords[:2],
        eff_neighbors=1,
        grid_positions=[(0, 0), (1, 0)],
        grid_cols=2,
        grid_rows=1,
        atlas_cols=2,
        atlas_rows=1,
        top_similar=[[{"id": "Pajek/Cities", "score": 0.9}], [{"id": "HB/bcsstk01", "score": 0.9}]],
    )
    validate_catalog_data(dt_only_payload, web_public_dir=None, require_expanded_fields=True)
    assert "Multilevel" not in dt_only_payload["summary"]["method"]


def test_build_sprite_atlas_tier_from_paths_dimensions_colors_and_padding(tmp_path: Path) -> None:
    colors = [(220, 40, 40), (40, 200, 70), (50, 120, 240)]
    thumb_paths: list[Path] = []
    for idx, rgb in enumerate(colors):
        path = tmp_path / f"thumb_{idx}.webp"
        Image.new("RGB", (64, 64), rgb).save(path, format="WEBP", lossless=True)
        thumb_paths.append(path)

    for tile_size in (32, 64, 128):
        out_path = tmp_path / f"atlas_{tile_size}.webp"
        cols, rows = build_sprite_atlas_tier_from_paths(thumb_paths, out_path, tile_size=tile_size)
        assert (cols, rows) == (2, 2)
        assert out_path.is_file() and out_path.stat().st_size > 0
        # Ensure atomic save left no temp files behind
        assert not list(tmp_path.glob(f".atlas_{tile_size}.webp.*"))

        with Image.open(out_path) as atlas_img:
            assert atlas_img.size == (2 * tile_size, 2 * tile_size)
            rgb_img = atlas_img.convert("RGB")
            half = tile_size // 2
            for idx, expected in enumerate(colors):
                cx = (idx % cols) * tile_size + half
                cy = (idx // cols) * tile_size + half
                actual = rgb_img.getpixel((cx, cy))
                assert isinstance(actual, tuple)
                assert max(abs(a - b) for a, b in zip(actual, expected, strict=True)) <= 12
            # Trailing unused cell (col=1, row=1) must be filled with BG_RGB (#0b0f17)
            bg_actual = rgb_img.getpixel((tile_size + half, tile_size + half))
            assert isinstance(bg_actual, tuple)
            assert max(abs(a - b) for a, b in zip(bg_actual, BG_RGB, strict=True)) <= 6

    single_out = tmp_path / "atlas_single.webp"
    assert build_sprite_atlas_tier_from_paths(thumb_paths[:1], single_out, tile_size=32) == (1, 1)
    with Image.open(single_out) as single_img:
        assert single_img.size == (32, 32)


def test_build_sprite_atlas_tier_from_paths_validates_inputs(tmp_path: Path) -> None:
    thumb = tmp_path / "t.webp"
    Image.new("RGB", (16, 16), BG_RGB).save(thumb, format="WEBP")

    with pytest.raises(ValueError, match="non-empty"):
        build_sprite_atlas_tier_from_paths([], tmp_path / "atlas_32.webp", tile_size=32)
    with pytest.raises(ValueError, match="tile_size"):
        build_sprite_atlas_tier_from_paths([thumb], tmp_path / "atlas_0.webp", tile_size=0)
    with pytest.raises(ValueError, match="tile_size"):
        build_sprite_atlas_tier_from_paths([thumb], tmp_path / "atlas_neg.webp", tile_size=-32)
