"""Tests for pipeline.build_social_assets (grid selection, LAP assignment, and PNG outputs)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline.build_social_assets import (
    MAX_OGP_BYTES,
    MAX_SNS_BYTES,
    assign_rectangular_grid,
    build_social_assets,
    choose_grid_shape,
    render_ogp_image,
    render_pure_grid_image,
    render_showcase_image,
)


def test_choose_grid_shape_exact_and_fallback() -> None:
    assert choose_grid_shape(330, 2.65) == (30, 11)
    assert choose_grid_shape(330, 1.45) == (22, 15)

    cols, rows = choose_grid_shape(17, 1.5)
    assert cols * rows >= 17
    assert cols >= 1 and rows >= 1


def test_assign_rectangular_grid_bijection_and_determinism() -> None:
    src_cols, src_rows = 6, 5
    matrices = [
        {
            "id": f"G/m{idx}",
            "slug": f"G__m{idx}",
            "group": "G",
            "kind": "structural problem",
            "grid": {"col": idx % src_cols, "row": idx // src_cols},
        }
        for idx in range(30)
    ]

    assign_a = assign_rectangular_grid(matrices, src_cols, src_rows, 10, 3)
    assign_b = assign_rectangular_grid(matrices, src_cols, src_rows, 10, 3)

    assert assign_a == assign_b
    assert len(assign_a) == 30
    assert len(set(assign_a)) == 30
    assert all(0 <= col < 10 and 0 <= row < 3 for col, row in assign_a)


def test_build_social_assets_synthetic_smoke(tmp_path: Path) -> None:
    thumbs_dir = tmp_path / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    src_cols, src_rows = 6, 5
    matrices = []
    for idx in range(30):
        slug = f"Grp{idx % 3}__m{idx}"
        img = Image.new("RGB", (64, 64), (11, 15, 23))
        for p in range(16, 48):
            img.putpixel((p, p), (56, 189, 248))
        img.save(thumbs_dir / f"{slug}.webp", format="WEBP")
        matrices.append(
            {
                "id": f"Grp{idx % 3}/m{idx}",
                "slug": slug,
                "group": f"Grp{idx % 3}",
                "kind": f"kind {idx % 4}",
                "grid": {"col": idx % src_cols, "row": idx // src_cols},
            }
        )

    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "version": 1,
                "summary": {
                    "renderedCount": 30,
                    "groupsCount": 3,
                    "kindsCount": 4,
                },
                "grid": {"cols": src_cols, "rows": src_rows},
                "matrices": matrices,
            }
        ),
        encoding="utf-8",
    )

    ogp_out = tmp_path / "ogp.png"
    showcase_out = tmp_path / "sns_grid_showcase.png"
    pure_out = tmp_path / "sns_grid_pure.png"

    result = build_social_assets(
        repo_root=tmp_path,
        catalog_path=catalog_path,
        thumbs_dir=thumbs_dir,
        ogp_out=ogp_out,
        showcase_out=showcase_out,
        pure_out=pure_out,
    )

    assert result["ogp"]["grid"] == (10, 3)
    assert result["showcase"]["grid"] == (6, 5)

    with Image.open(ogp_out) as im:
        assert im.format == "PNG"
        assert im.size == (1200, 630)
    with Image.open(showcase_out) as im:
        assert im.format == "PNG"
        assert im.size == (2400, 1800)
    with Image.open(pure_out) as im:
        assert im.format == "PNG"
        assert im.size == (2400, 1656)


def test_live_social_assets_if_present() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ogp_path = repo_root / "web" / "public" / "images" / "ogp.png"
    showcase_path = repo_root / "social" / "sns_grid_showcase.png"
    pure_path = repo_root / "social" / "sns_grid_pure.png"

    if not ogp_path.is_file():
        pytest.skip("Generated social assets not present")

    assert ogp_path.stat().st_size <= MAX_OGP_BYTES
    with Image.open(ogp_path) as im:
        assert im.format == "PNG"
        assert im.size == (1200, 630)

    for path in (showcase_path, pure_path):
        assert path.is_file()
        assert path.stat().st_size < 5_000_000
        with Image.open(path) as im:
            assert im.format == "PNG"
            assert im.width >= 1200 and im.height >= 828


def _make_noisy_thumbs(thumbs_dir: Path, count: int, *, tile_px: int = 32) -> list[dict[str, object]]:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    src_cols = math.ceil(math.sqrt(count))
    rng = np.random.default_rng(2026)

    # Create a diverse pool of non-uniform noisy graph-like tiles and permute per matrix
    pool_size = 64
    pool: list[np.ndarray] = []
    for _ in range(pool_size):
        arr = np.full((tile_px, tile_px, 3), (11, 15, 23), dtype=np.uint8)
        mask = rng.random((tile_px, tile_px)) < 0.45
        noise = rng.integers(35, 255, size=(tile_px, tile_px, 3), dtype=np.uint8)
        arr[mask] = noise[mask]
        pool.append(arr)

    matrices: list[dict[str, object]] = []
    for idx in range(count):
        slug = f"Grp{idx % 12}__m{idx}"
        tile_arr = pool[idx % pool_size]
        # Inject per-tile high-frequency variation so tiles are non-identical
        tile_mod = tile_arr.copy()
        rx = int(rng.integers(0, tile_px))
        ry = int(rng.integers(0, tile_px))
        tile_mod[ry, rx] = (56, 189, 248)
        Image.fromarray(tile_mod, mode="RGB").save(thumbs_dir / f"{slug}.webp", format="WEBP")
        matrices.append(
            {
                "id": f"Grp{idx % 12}/m{idx}",
                "slug": slug,
                "group": f"Grp{idx % 12}",
                "kind": f"kind {idx % 8}",
                "grid": {"col": idx % src_cols, "row": idx // src_cols},
            }
        )
    return matrices


def test_build_social_assets_scale_2872_noisy_tiles(tmp_path: Path) -> None:
    count = 2872
    thumbs_dir = tmp_path / "thumbs"
    matrices = _make_noisy_thumbs(thumbs_dir, count, tile_px=32)
    src_cols = math.ceil(math.sqrt(count))
    src_rows = math.ceil(count / src_cols)

    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "version": 1,
                "summary": {
                    "renderedCount": count,
                    "groupsCount": 12,
                    "kindsCount": 8,
                    "method": "DegTether Cauchy + OOC Multilevel",
                },
                "grid": {"cols": src_cols, "rows": src_rows},
                "matrices": matrices,
            }
        ),
        encoding="utf-8",
    )

    ogp_out = tmp_path / "ogp.png"
    showcase_out = tmp_path / "sns_grid_showcase.png"
    pure_out = tmp_path / "sns_grid_pure.png"

    result = build_social_assets(
        repo_root=tmp_path,
        catalog_path=catalog_path,
        thumbs_dir=thumbs_dir,
        ogp_out=ogp_out,
        showcase_out=showcase_out,
        pure_out=pure_out,
    )

    assert result["ogp"]["size"] == (1200, 630)
    assert result["ogp"]["bytes"] <= MAX_OGP_BYTES
    assert result["showcase"]["bytes"] <= MAX_SNS_BYTES
    assert result["pure"]["bytes"] <= MAX_SNS_BYTES
    assert result["showcase"]["size"][0] >= 1200 and result["showcase"]["size"][1] >= 900
    assert result["pure"]["size"][0] >= 1200 and result["pure"]["size"][1] >= 828

    with Image.open(ogp_out) as im:
        assert im.format == "PNG"
        assert im.size == (1200, 630)
    with Image.open(showcase_out) as im:
        assert im.format == "PNG"
        assert im.size == result["showcase"]["size"]
    with Image.open(pure_out) as im:
        assert im.format == "PNG"
        assert im.size == result["pure"]["size"]


def test_build_social_assets_fails_fast_on_oversized_sns_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thumbs_dir = tmp_path / "thumbs"
    matrices = _make_noisy_thumbs(thumbs_dir, 30, tile_px=32)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "version": 1,
                "summary": {"renderedCount": 30, "groupsCount": 12, "kindsCount": 8},
                "grid": {"cols": 6, "rows": 5},
                "matrices": matrices,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("pipeline.build_social_assets.MAX_SNS_BYTES", 1000)
    with pytest.raises(RuntimeError, match="MAX_SNS_BYTES"):
        build_social_assets(
            repo_root=tmp_path,
            catalog_path=catalog_path,
            thumbs_dir=thumbs_dir,
            ogp_out=tmp_path / "ogp.png",
            showcase_out=tmp_path / "showcase.png",
            pure_out=tmp_path / "pure.png",
        )


def test_render_dense_grid_handles_gap_collapse_without_overflow(tmp_path: Path) -> None:
    thumbs_dir = tmp_path / "thumbs"
    matrices = _make_noisy_thumbs(thumbs_dir, 20, tile_px=16)
    summary = {"renderedCount": 20, "groupsCount": 12, "kindsCount": 8, "method": "Multilevel"}
    # Simulate dense grid dimensions (cols >= 40, small tile_px < 4) using a subset of assignments
    assignments = [(i, 0) for i in range(20)]

    ogp = render_ogp_image(matrices, summary, assignments, 300, 150, thumbs_dir)
    assert ogp.size == (1200, 630)

    showcase = render_showcase_image(
        matrices, summary, assignments, 300, 150, thumbs_dir, width=1200, height=900
    )
    assert showcase.size == (1200, 900)

    pure = render_pure_grid_image(
        matrices, assignments, 300, 150, thumbs_dir, width=1200, height=828
    )
    assert pure.size == (1200, 828)
