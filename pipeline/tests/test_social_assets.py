"""Tests for pipeline.build_social_assets (grid selection, LAP assignment, and PNG outputs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from pipeline.build_social_assets import (
    MAX_OGP_BYTES,
    assign_rectangular_grid,
    build_social_assets,
    choose_grid_shape,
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
    repo_root = Path("/Users/likr/suite-sparse-catalog")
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
            assert im.width >= 1600 and im.height >= 1100
