"""Schema validation helper and tests for web/public/data/catalog.json (SPEC §3.6)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image


def validate_catalog_data(
    data: dict[str, Any],
    web_public_dir: Path | None = None,
    *,
    require_expanded_fields: bool = True,
) -> None:
    """Validate catalog.json structure and invariants."""
    assert data["version"] == 1
    assert isinstance(data["generatedAt"], str) and data["generatedAt"]

    summary = data["summary"]
    matrices = data["matrices"]
    skipped = data["skipped"]
    k = len(matrices)

    assert summary["renderedCount"] == k
    assert summary["skippedCount"] == len(skipped)
    assert summary["failedCount"] >= 0
    assert summary["totalMatched"] >= k + len(skipped)
    assert summary["groupsCount"] == len({m["group"] for m in matrices})
    assert summary["kindsCount"] == len({m["kind"] for m in matrices})
    assert isinstance(summary["umapParams"], dict)

    atlas = data["atlas"]
    grid = data["grid"]
    assert atlas["url"] == "images/atlas_128.webp"
    assert atlas["tileSize"] == 128
    assert atlas["cols"] >= 1 and atlas["rows"] >= 1
    assert atlas["cols"] * atlas["rows"] >= k
    assert grid["cols"] >= 1 and grid["rows"] >= 1
    assert grid["cols"] * grid["rows"] >= k

    ids = {m["id"] for m in matrices}
    assert len(ids) == k
    assert len({m["slug"] for m in matrices}) == k

    seen_grid: set[tuple[int, int]] = set()
    seen_atlas_idx: set[int] = set()
    expected_top_k = min(8, max(0, k - 1))

    for m in matrices:
        assert m["id"] == f"{m['group']}/{m['name']}"
        assert m["slug"] == f"{m['group']}__{m['name']}"
        assert isinstance(m["nrows"], int) and m["nrows"] >= 1
        assert isinstance(m["ncols"], int) and m["ncols"] >= 1
        assert isinstance(m["nnz"], int) and m["nnz"] >= 1
        if require_expanded_fields or "isBipartite" in m:
            assert isinstance(m["isBipartite"], bool)
            assert m["isBipartite"] == (m["nrows"] != m["ncols"])
        assert m["vLcc"] >= 2
        assert 1 <= m["eLcc"] <= 100_000_000
        assert m["rawComponents"] >= 1

        layout = m["layout"]
        assert isinstance(layout, dict)
        assert isinstance(layout["method"], str) and layout["method"]
        assert isinstance(layout["backend"], str) and layout["backend"]
        if require_expanded_fields or "residency" in layout:
            assert layout["residency"] in ("InCore", "OutOfCore")
        for key in ("optMs", "prepMs", "totalMs", "peakRssMb", "metalAllocMb"):
            assert isinstance(layout[key], (int, float)) and math.isfinite(layout[key])

        ux = m["umap"]["x"]
        uy = m["umap"]["y"]
        assert isinstance(ux, (int, float)) and math.isfinite(ux)
        assert isinstance(uy, (int, float)) and math.isfinite(uy)
        assert 0.0 <= ux <= 1.0
        assert 0.0 <= uy <= 1.0

        gc = m["grid"]["col"]
        gr = m["grid"]["row"]
        assert isinstance(gc, int) and 0 <= gc < grid["cols"]
        assert isinstance(gr, int) and 0 <= gr < grid["rows"]
        assert (gc, gr) not in seen_grid
        seen_grid.add((gc, gr))

        aidx = m["atlasIndex"]
        assert isinstance(aidx, int) and 0 <= aidx < k
        assert aidx not in seen_atlas_idx
        seen_atlas_idx.add(aidx)

        top_sim = m["topSimilar"]
        assert len(top_sim) == expected_top_k
        prev_score = float("inf")
        seen_sim: set[str] = set()
        for sim in top_sim:
            sid = sim["id"]
            score = sim["score"]
            assert sid != m["id"]
            assert sid in ids
            assert sid not in seen_sim
            seen_sim.add(sid)
            assert isinstance(score, (int, float)) and math.isfinite(score)
            assert score <= prev_score + 1e-12
            prev_score = score

        assert not m["thumbUrl"].startswith("/")
        assert not m["fullUrl"].startswith("/")
        assert m["suiteSparseUrl"] == f"https://sparse.tamu.edu/{m['group']}/{m['name']}"

        if web_public_dir is not None:
            thumb_file = web_public_dir / m["thumbUrl"]
            full_file = web_public_dir / m["fullUrl"]
            assert thumb_file.is_file() and thumb_file.stat().st_size > 0
            assert full_file.is_file() and full_file.stat().st_size > 0
            with Image.open(thumb_file) as ti:
                assert ti.size == (256, 256)
            with Image.open(full_file) as fi:
                assert fi.size == (2048, 2048)

    if web_public_dir is not None:
        atlas_file = web_public_dir / atlas["url"]
        assert atlas_file.is_file() and atlas_file.stat().st_size > 0
        with Image.open(atlas_file) as ai:
            assert ai.size == (atlas["cols"] * 128, atlas["rows"] * 128)
        for mip_tile in (64, 32):
            mip_file = atlas_file.with_name(f"atlas_{mip_tile}.webp")
            if mip_file.is_file():
                assert mip_file.stat().st_size > 0
                with Image.open(mip_file) as mi:
                    assert mi.size == (atlas["cols"] * mip_tile, atlas["rows"] * mip_tile)


def test_synthetic_catalog_schema_validation() -> None:
    sample = {
        "version": 1,
        "generatedAt": "2026-12-18T05:00:00Z",
        "summary": {
            "totalMatched": 2,
            "renderedCount": 2,
            "skippedCount": 0,
            "failedCount": 0,
            "groupsCount": 2,
            "kindsCount": 1,
            "method": "DegTether Cauchy (Metal in-core, seed=42, iters=2000)",
            "embedding": "DINOv2 ViT-S/14 + D4 (8-way dihedral mean, 384-d L2)",
            "umapParams": {"nNeighbors": 2, "minDist": 0.22, "metric": "cosine", "randomState": 42},
        },
        "atlas": {"url": "images/atlas_128.webp", "tileSize": 128, "cols": 2, "rows": 1},
        "grid": {"cols": 2, "rows": 1},
        "matrices": [
            {
                "id": "A/m1",
                "slug": "A__m1",
                "group": "A",
                "name": "m1",
                "kind": "structural problem",
                "nrows": 1000,
                "ncols": 1000,
                "nnz": 1_000_000,
                "isBipartite": False,
                "isReal": True,
                "isBinary": False,
                "is2d3d": True,
                "isSpd": False,
                "patternSymmetry": 1.0,
                "numericSymmetry": 1.0,
                "vLcc": 1000,
                "eLcc": 500000,
                "rawComponents": 1,
                "layout": {
                    "method": "DegTether",
                    "backend": "Metal",
                    "residency": "InCore",
                    "optMs": 100.0,
                    "prepMs": 10.0,
                    "totalMs": 120.0,
                    "peakRssMb": 64.0,
                    "metalAllocMb": 32.0,
                },
                "umap": {"x": 0.25, "y": 0.5},
                "grid": {"col": 0, "row": 0},
                "atlasIndex": 0,
                "topSimilar": [{"id": "B/m2", "score": 0.91}],
                "thumbUrl": "images/thumbs/A__m1.webp",
                "fullUrl": "images/full/A__m1.webp",
                "suiteSparseUrl": "https://sparse.tamu.edu/A/m1",
            },
            {
                "id": "B/m2",
                "slug": "B__m2",
                "group": "B",
                "name": "m2",
                "kind": "structural problem",
                "nrows": 2000,
                "ncols": 2000,
                "nnz": 2_000_000,
                "isBipartite": False,
                "isReal": True,
                "isBinary": False,
                "is2d3d": False,
                "isSpd": True,
                "patternSymmetry": 1.0,
                "numericSymmetry": 1.0,
                "vLcc": 2000,
                "eLcc": 1000000,
                "rawComponents": 1,
                "layout": {
                    "method": "DegTether",
                    "backend": "Metal",
                    "residency": "InCore",
                    "optMs": 200.0,
                    "prepMs": 20.0,
                    "totalMs": 230.0,
                    "peakRssMb": 128.0,
                    "metalAllocMb": 64.0,
                },
                "umap": {"x": 0.75, "y": 0.5},
                "grid": {"col": 1, "row": 0},
                "atlasIndex": 1,
                "topSimilar": [{"id": "A/m1", "score": 0.91}],
                "thumbUrl": "images/thumbs/B__m2.webp",
                "fullUrl": "images/full/B__m2.webp",
                "suiteSparseUrl": "https://sparse.tamu.edu/B/m2",
            },
        ],
        "skipped": [],
    }
    validate_catalog_data(sample, web_public_dir=None)


def test_synthetic_expanded_bipartite_and_ooc_schema_validation() -> None:
    sample = {
        "version": 1,
        "generatedAt": "2026-12-18T16:30:00Z",
        "summary": {
            "totalMatched": 3,
            "renderedCount": 3,
            "skippedCount": 0,
            "failedCount": 0,
            "groupsCount": 3,
            "kindsCount": 2,
            "method": "DegTether Cauchy + OOC Multilevel",
            "embedding": "DINOv2 ViT-S/14 + D4 (8-way dihedral mean, 384-d L2)",
            "umapParams": {"nNeighbors": 2, "minDist": 0.22, "metric": "cosine", "randomState": 42},
        },
        "atlas": {"url": "images/atlas_128.webp", "tileSize": 128, "cols": 2, "rows": 2},
        "grid": {"cols": 2, "rows": 2},
        "matrices": [
            {
                "id": "Mycielski/mycielskian2",
                "slug": "Mycielski__mycielskian2",
                "group": "Mycielski",
                "name": "mycielskian2",
                "kind": "undirected graph",
                "nrows": 2,
                "ncols": 2,
                "nnz": 2,
                "isBipartite": False,
                "isReal": False,
                "isBinary": True,
                "is2d3d": False,
                "isSpd": False,
                "patternSymmetry": 1.0,
                "numericSymmetry": 1.0,
                "vLcc": 2,
                "eLcc": 1,
                "rawComponents": 1,
                "layout": {
                    "method": "DegTether",
                    "backend": "Metal",
                    "residency": "InCore",
                    "optMs": 1.0,
                    "prepMs": 0.5,
                    "totalMs": 2.0,
                    "peakRssMb": 12.0,
                    "metalAllocMb": 1.0,
                },
                "umap": {"x": 0.2, "y": 0.2},
                "grid": {"col": 0, "row": 0},
                "atlasIndex": 0,
                "topSimilar": [
                    {"id": "Pajek/Cities", "score": 0.8},
                    {"id": "DIMACS10/kron_g500-logn21", "score": 0.4},
                ],
                "thumbUrl": "images/thumbs/Mycielski__mycielskian2.webp",
                "fullUrl": "images/full/Mycielski__mycielskian2.webp",
                "suiteSparseUrl": "https://sparse.tamu.edu/Mycielski/mycielskian2",
            },
            {
                "id": "Pajek/Cities",
                "slug": "Pajek__Cities",
                "group": "Pajek",
                "name": "Cities",
                "kind": "bipartite graph",
                "nrows": 55,
                "ncols": 46,
                "nnz": 1342,
                "isBipartite": True,
                "isReal": True,
                "isBinary": False,
                "is2d3d": False,
                "isSpd": False,
                "patternSymmetry": 0.0,
                "numericSymmetry": 0.0,
                "vLcc": 101,
                "eLcc": 1342,
                "rawComponents": 1,
                "layout": {
                    "method": "DegTether",
                    "backend": "Metal",
                    "residency": "InCore",
                    "optMs": 2.0,
                    "prepMs": 1.0,
                    "totalMs": 3.5,
                    "peakRssMb": 14.0,
                    "metalAllocMb": 1.5,
                },
                "umap": {"x": 0.5, "y": 0.5},
                "grid": {"col": 1, "row": 0},
                "atlasIndex": 1,
                "topSimilar": [
                    {"id": "Mycielski/mycielskian2", "score": 0.8},
                    {"id": "DIMACS10/kron_g500-logn21", "score": 0.5},
                ],
                "thumbUrl": "images/thumbs/Pajek__Cities.webp",
                "fullUrl": "images/full/Pajek__Cities.webp",
                "suiteSparseUrl": "https://sparse.tamu.edu/Pajek/Cities",
            },
            {
                "id": "DIMACS10/kron_g500-logn21",
                "slug": "DIMACS10__kron_g500-logn21",
                "group": "DIMACS10",
                "name": "kron_g500-logn21",
                "kind": "undirected graph",
                "nrows": 2097152,
                "ncols": 2097152,
                "nnz": 182081864,
                "isBipartite": False,
                "isReal": False,
                "isBinary": True,
                "is2d3d": False,
                "isSpd": False,
                "patternSymmetry": 1.0,
                "numericSymmetry": 1.0,
                "vLcc": 1543901,
                "eLcc": 91040932,
                "rawComponents": 553251,
                "layout": {
                    "method": "Multilevel",
                    "backend": "Metal",
                    "residency": "OutOfCore",
                    "optMs": 45000.0,
                    "prepMs": 8000.0,
                    "totalMs": 55000.0,
                    "peakRssMb": 3200.0,
                    "metalAllocMb": 1800.0,
                },
                "umap": {"x": 0.8, "y": 0.8},
                "grid": {"col": 0, "row": 1},
                "atlasIndex": 2,
                "topSimilar": [
                    {"id": "Pajek/Cities", "score": 0.5},
                    {"id": "Mycielski/mycielskian2", "score": 0.4},
                ],
                "thumbUrl": "images/thumbs/DIMACS10__kron_g500-logn21.webp",
                "fullUrl": "images/full/DIMACS10__kron_g500-logn21.webp",
                "suiteSparseUrl": "https://sparse.tamu.edu/DIMACS10/kron_g500-logn21",
            },
        ],
        "skipped": [],
    }
    validate_catalog_data(sample, web_public_dir=None, require_expanded_fields=True)


def test_validate_catalog_atlas_mipmap_tiers(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    thumbs_dir = images_dir / "thumbs"
    full_dir = images_dir / "full"
    thumbs_dir.mkdir(parents=True)
    full_dir.mkdir(parents=True)
    Image.new("RGB", (256, 256), (11, 15, 23)).save(thumbs_dir / "A__m1.webp", format="WEBP")
    Image.new("RGB", (2048, 2048), (11, 15, 23)).save(full_dir / "A__m1.webp", format="WEBP")
    Image.new("RGB", (128, 128), (11, 15, 23)).save(images_dir / "atlas_128.webp", format="WEBP")

    sample = {
        "version": 1,
        "generatedAt": "2026-12-19T00:00:00Z",
        "summary": {
            "totalMatched": 1,
            "renderedCount": 1,
            "skippedCount": 0,
            "failedCount": 0,
            "groupsCount": 1,
            "kindsCount": 1,
            "method": "DegTether Cauchy",
            "embedding": "DINOv2 ViT-S/14 + D4",
            "umapParams": {"nNeighbors": 2, "minDist": 0.22, "metric": "cosine", "randomState": 42},
        },
        "atlas": {"url": "images/atlas_128.webp", "tileSize": 128, "cols": 1, "rows": 1},
        "grid": {"cols": 1, "rows": 1},
        "matrices": [
            {
                "id": "A/m1",
                "slug": "A__m1",
                "group": "A",
                "name": "m1",
                "kind": "structural problem",
                "nrows": 100,
                "ncols": 100,
                "nnz": 500,
                "isBipartite": False,
                "isReal": True,
                "isBinary": False,
                "is2d3d": False,
                "isSpd": False,
                "patternSymmetry": 1.0,
                "numericSymmetry": 1.0,
                "vLcc": 100,
                "eLcc": 250,
                "rawComponents": 1,
                "layout": {
                    "method": "DegTether",
                    "backend": "Metal",
                    "residency": "InCore",
                    "optMs": 10.0,
                    "prepMs": 2.0,
                    "totalMs": 15.0,
                    "peakRssMb": 12.0,
                    "metalAllocMb": 4.0,
                },
                "umap": {"x": 0.5, "y": 0.5},
                "grid": {"col": 0, "row": 0},
                "atlasIndex": 0,
                "topSimilar": [],
                "thumbUrl": "images/thumbs/A__m1.webp",
                "fullUrl": "images/full/A__m1.webp",
                "suiteSparseUrl": "https://sparse.tamu.edu/A/m1",
            }
        ],
        "skipped": [],
    }

    # Optional mipmap tiers absent -> valid
    validate_catalog_data(sample, web_public_dir=tmp_path)

    # Valid mipmap tiers present -> valid
    Image.new("RGB", (64, 64), (11, 15, 23)).save(images_dir / "atlas_64.webp", format="WEBP")
    Image.new("RGB", (32, 32), (11, 15, 23)).save(images_dir / "atlas_32.webp", format="WEBP")
    validate_catalog_data(sample, web_public_dir=tmp_path)

    # Mismatched mipmap dimension -> rejected
    Image.new("RGB", (48, 48), (11, 15, 23)).save(images_dir / "atlas_32.webp", format="WEBP")
    with pytest.raises(AssertionError):
        validate_catalog_data(sample, web_public_dir=tmp_path)


def test_live_catalog_json_if_present() -> None:
    web_public = Path(__file__).resolve().parents[2] / "web" / "public"
    catalog_path = web_public / "data" / "catalog.json"
    if not catalog_path.is_file():
        pytest.skip("web/public/data/catalog.json not yet generated")
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    matrices = data.get("matrices", [])
    has_expanded = len(matrices) > 330 or (bool(matrices) and "isBipartite" in matrices[0])
    validate_catalog_data(data, web_public_dir=web_public, require_expanded_fields=has_expanded)
