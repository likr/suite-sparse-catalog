"""Black-box unit tests for pipeline.ssstats and pipeline.mm_loader."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from pipeline.mm_loader import (
    SkipMatrixError,
    parse_mtx_and_extract_lcc,
    write_edge_bin_v1,
)
from pipeline.ssstats import PILOT_IDS, MatrixEntry, load_ssstats


def _write_mtx(path: Path, text: str, encoding: str = "latin-1") -> Path:
    path.write_bytes(text.encode(encoding))
    return path


def test_parse_coordinate_symmetric_with_latin1_comments_blanks_and_self_loops(
    tmp_path: Path,
) -> None:
    # Includes ISO-8859-1 bytes (e.g. é, ü), blank lines, self-loops, and duplicates.
    mtx_text = (
        "%%MatrixMarket matrix coordinate real symmetric\n"
        "% Author: José Müller (latin-1: \xe9 \xfc)\n"
        "\n"
        "% Another comment before dimensions\n"
        "4 4 6\n"
        "\n"
        "% Comment inside coordinate stream\n"
        "1 1 5.0\n"
        "2 1 1.5\n"
        "1 2 1.5\n"
        "\n"
        "3 2 -2.0\n"
        "4 3 3.25\n"
        "4 4 9.0\n"
    )
    mtx_path = _write_mtx(tmp_path / "sym.mtx", mtx_text)
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert v_lcc == 4
    assert n_components == 1
    assert sym_edge_count == 3
    assert edges.dtype == np.uint32
    assert edges.shape == (3, 2)
    assert edges.tolist() == [[0, 1], [1, 2], [2, 3]]


@pytest.mark.parametrize(
    ("header", "body", "expected_edges"),
    [
        (
            "%%MatrixMarket matrix coordinate real general",
            "3 3 4\n1 2 1.0\n2 1 2.0\n2 3 3.0\n3 3 4.0\n",
            [[0, 1], [1, 2]],
        ),
        (
            "%%MatrixMarket matrix coordinate pattern general",
            "3 3 3\n3 1\n1 3\n2 1\n",
            [[0, 1], [0, 2]],
        ),
        (
            "%%MatrixMarket matrix coordinate complex hermitian",
            "3 3 4\n1 1 1.0 0.0\n2 1 0.5 -0.25\n3 2 1.0 2.0\n3 1 0.0 0.1\n",
            [[0, 1], [0, 2], [1, 2]],
        ),
        (
            "%%MatrixMarket matrix coordinate integer skew-symmetric",
            "3 3 2\n2 1 -7\n3 2 4\n",
            [[0, 1], [1, 2]],
        ),
    ],
)
def test_parse_coordinate_variants_and_dedup(
    tmp_path: Path,
    header: str,
    body: str,
    expected_edges: list[list[int]],
) -> None:
    mtx_path = _write_mtx(tmp_path / "variant.mtx", f"{header}\n{body}")
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert v_lcc == 3
    assert n_components == 1
    assert sym_edge_count == len(expected_edges)
    assert edges.dtype == np.uint32
    assert edges.tolist() == expected_edges


def test_lcc_ascending_vertex_id_tie_breaking(tmp_path: Path) -> None:
    # Component A: vertices {2, 3, 4} (size 3, min ID 2)
    # Component B: vertices {5, 6, 7} (size 3, min ID 5)
    # Component C: vertices {0, 1}    (size 2, min ID 0)
    # Tie between A and B (both size 3) must pick A (min ID 2 < 5),
    # renumbering {2, 3, 4} -> {0, 1, 2} in ascending original ID order.
    mtx_text = (
        "%%MatrixMarket matrix coordinate pattern symmetric\n"
        "8 8 5\n"
        "1 2\n"   # orig (0, 1) -> size 2
        "6 7\n"   # orig (5, 6)
        "7 8\n"   # orig (6, 7) -> size 3
        "3 4\n"   # orig (2, 3)
        "4 5\n"   # orig (3, 4) -> size 3
    )
    mtx_path = _write_mtx(tmp_path / "tiebreak.mtx", mtx_text)
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert n_components == 3
    assert sym_edge_count == 5
    assert v_lcc == 3
    assert edges.tolist() == [[0, 1], [1, 2]]


def test_lcc_picks_largest_component_and_preserves_ascending_order(tmp_path: Path) -> None:
    # Small component {0, 1} (size 2) vs larger component {2, 4, 5} (size 3).
    # Vertex 3 is isolated. Larger component {2, 4, 5} -> {0, 1, 2}.
    mtx_text = (
        "%%MatrixMarket matrix coordinate pattern general\n"
        "6 6 3\n"
        "1 2\n"
        "5 3\n"  # orig (4, 2) -> lcc (1, 0) -> canonical (0, 1)
        "6 5\n"  # orig (5, 4) -> lcc (2, 1) -> canonical (1, 2)
    )
    mtx_path = _write_mtx(tmp_path / "largest.mtx", mtx_text)
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert n_components == 3
    assert sym_edge_count == 3
    assert v_lcc == 3
    assert edges.tolist() == [[0, 1], [1, 2]]


def test_array_format_raises_skip_matrix_error(tmp_path: Path) -> None:
    mtx_text = (
        "%%MatrixMarket matrix array real general\n"
        "2 2\n"
        "1.0\n2.0\n3.0\n4.0\n"
    )
    mtx_path = _write_mtx(tmp_path / "dense.mtx", mtx_text)
    with pytest.raises(SkipMatrixError, match="array"):
        parse_mtx_and_extract_lcc(mtx_path)


def test_write_edge_bin_v1_round_trip(tmp_path: Path) -> None:
    edges = np.array([[0, 1], [0, 3], [1, 2], [2, 3]], dtype=np.uint32)
    v_lcc = 4
    bin_path = tmp_path / "graph.bin"
    write_edge_bin_v1(bin_path, v_lcc, edges)

    raw = bin_path.read_bytes()
    assert len(raw) == 8 + 8 * len(edges)
    hdr_v, hdr_e = struct.unpack("<II", raw[:8])
    assert hdr_v == v_lcc
    assert hdr_e == len(edges)

    payload = np.frombuffer(raw[8:], dtype="<u4").reshape(-1, 2)
    assert np.array_equal(payload, edges)
    assert np.all(payload[:, 0] < payload[:, 1])
    assert np.all(payload[:, 1] < v_lcc)


def test_ssstats_csv_parsing_and_square_1m_10m_filter(tmp_path: Path) -> None:
    csv_path = tmp_path / "ssstats.csv"
    # Line 0: total count, Line 1: timestamp, Lines 2+: 13 columns.
    rows = [
        "7",
        "31-Oct-2023 18:12:37",
        # Included: exact lower bound 1,000,000
        "ZGroup,mat_low,1000,1000,1000000,1,0,0,1,1.0,1.0,structural problem,1000000",
        # Included: exact upper bound 10,000,000
        "AGroup,mat_high,50000,50000,10000000,0,1,1,0,0.5,0.0,directed graph,10000000",
        # Excluded: nnz = 999,999
        "AGroup,too_small,1000,1000,999999,1,0,0,0,1.0,1.0,2D/3D problem,999999",
        # Excluded: nnz = 10,000,001
        "AGroup,too_large,50000,50000,10000001,1,0,0,0,1.0,1.0,2D/3D problem,10000001",
        # Excluded: non-square
        "AGroup,rect,1000,2000,2000000,1,0,0,0,0.0,0.0,rectangular,2000000",
        # Included: middle value, test case-insensitive sorting
        "bGroup,Beta,10000,10000,2500000,1,0,1,1,1.0,0.8,circuit simulation problem,2500000",
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    entries = load_ssstats(csv_path, refresh=False)
    assert [e.id for e in entries] == [
        "AGroup/mat_high",
        "bGroup/Beta",
        "ZGroup/mat_low",
    ]

    first = entries[0]
    assert isinstance(first, MatrixEntry)
    assert first.slug == "AGroup__mat_high"
    assert first.tar_url == "https://sparse.tamu.edu/MM/AGroup/mat_high.tar.gz"
    assert first.page_url == "https://sparse.tamu.edu/AGroup/mat_high"
    assert first.is_binary == 1
    assert first.is_real == 0
    assert first.kind == "directed graph"


def test_live_ssstats_cache_if_present() -> None:
    live_csv = Path(__file__).resolve().parents[2] / "work" / "cache" / "ssstats.csv"
    if not live_csv.is_file():
        pytest.skip("work/cache/ssstats.csv not yet downloaded")
    entries = load_ssstats(live_csv, refresh=False)
    assert len(entries) == 330
    ids = {e.id for e in entries}
    for pid in PILOT_IDS:
        assert pid in ids
    for e in entries:
        assert e.nrows == e.ncols
        assert 1_000_000 <= e.nnz <= 10_000_000
