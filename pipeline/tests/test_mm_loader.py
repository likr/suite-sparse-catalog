"""Black-box unit tests for pipeline.ssstats and pipeline.mm_loader."""

from __future__ import annotations

import io
import struct
import tarfile
import urllib.error
import zlib
from pathlib import Path

import numpy as np
import pytest

import pipeline.mm_loader as mm_loader
from pipeline.mm_loader import (
    SkipMatrixError,
    download_and_extract_mtx,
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


def test_parse_rectangular_bipartite_conversion(tmp_path: Path) -> None:
    # 3x4 rectangular matrix -> bipartite graph on N = 3 + 4 = 7 vertices:
    # Component 1: rows {0, 1}, cols {0, 1} -> {0, 3}, {1, 3}, {1, 4} (size 4; note i=1,j=1 is NOT self-loop!)
    # Component 2: row {2}, col {3} -> {2, 6} (size 2)
    # Isolated vertex: col 2 -> vertex 5
    mtx_text = (
        "%%MatrixMarket matrix coordinate real general\n"
        "3 4 4\n"
        "1 1 1.0\n"
        "2 1 2.0\n"
        "2 2 3.0\n"
        "3 4 4.0\n"
    )
    mtx_path = _write_mtx(tmp_path / "bipartite.mtx", mtx_text)
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert n_components == 3
    assert sym_edge_count == 4
    assert v_lcc == 4
    # LCC vertices in ascending original ID order: {0, 1, 3, 4} -> {0, 1, 2, 3}
    assert edges.dtype == np.uint32
    assert edges.tolist() == [[0, 2], [1, 2], [1, 3]]


def test_parse_rectangular_minimal_1x2(tmp_path: Path) -> None:
    mtx_text = "%%MatrixMarket matrix coordinate pattern general\n1 2 1\n1 2\n"
    mtx_path = _write_mtx(tmp_path / "rect_1x2.mtx", mtx_text)
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert v_lcc == 2
    assert n_components == 2
    assert sym_edge_count == 1
    assert edges.tolist() == [[0, 1]]


def test_parse_mtx_leading_whitespace_indented_comments_and_dynamic_nnz(tmp_path: Path) -> None:
    # Header reports nnz=99, actual stream has 4 entries (3 off-diagonal) after leading
    # blank, whitespace-only, and indented '%' comment lines, plus varying column counts.
    mtx_text = (
        "%%MatrixMarket matrix coordinate real general\n"
        "4 4 99\n"
        "\n"
        "   \t  \n"
        "   % indented comment before first data line\n"
        "% column-0 comment\n"
        "  1 2 1.0\n"
        "\n"
        "   \n"
        "% mid-file comment\n"
        "2 3\n"
        "3 4 2.5 9.9\n"
        "4 4 0.0\n"
    )
    mtx_path = _write_mtx(tmp_path / "padded.mtx", mtx_text)
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert v_lcc == 4
    assert n_components == 1
    assert sym_edge_count == 3
    assert edges.tolist() == [[0, 1], [1, 2], [2, 3]]


def test_parse_mtx_multichunk_streaming(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mm_loader, "_PANDAS_CHUNK_ROWS", 3)
    lines = [
        "%%MatrixMarket matrix coordinate pattern general",
        "6 6 10",
        "1 2",
        "2 1",
        "2 3",
        "3 4",
        "4 5",
        "5 6",
        "6 5",
        "1 1",
        "3 2",
        "4 3",
    ]
    mtx_path = _write_mtx(tmp_path / "chunks.mtx", "\n".join(lines) + "\n")
    v_lcc, edges, n_components, sym_edge_count = parse_mtx_and_extract_lcc(mtx_path)

    assert v_lcc == 6
    assert n_components == 1
    assert sym_edge_count == 5
    assert edges.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]


@pytest.mark.parametrize(
    "mtx_text",
    [
        "%%MatrixMarket matrix coordinate pattern general\n0 4 1\n1 1\n",
        "%%MatrixMarket matrix coordinate pattern general\n1 1 1\n1 1\n",
        "%%MatrixMarket matrix coordinate pattern general\n4 4 -1\n1 2\n",
        "%%MatrixMarket matrix coordinate pattern general\n4294967296 4294967296 1\n1 2\n",
        "%%MatrixMarket matrix coordinate pattern general\n2147483648 2147483649 1\n1 2\n",
        "%%MatrixMarket matrix coordinate pattern general\n4 4 0\n",
        "%%MatrixMarket matrix coordinate pattern general\n4 4 0\n\n   \n  % trailing only\n",
        "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 3\n1 1\n2 2\n3 3\n",
        "%%MatrixMarket matrix coordinate pattern general\n4 4 1\n5 1\n",
        "%%MatrixMarket matrix coordinate pattern general\n3 4 1\n1 5\n",
        "%%MatrixMarket matrix coordinate pattern general\n4 4 2\n1 2\n3\n",
        "%%MatrixMarket matrix coordinate pattern general\n4 4 2\n1 2\nabc 3\n",
        "%%MatrixMarket matrix coordinate pattern general\n5 5 1\n99999999999999999999 2\n",
    ],
)
def test_parse_mtx_invalid_or_degenerate_raises_skip_matrix_error(
    tmp_path: Path,
    mtx_text: str,
) -> None:
    mtx_path = _write_mtx(tmp_path / "bad.mtx", mtx_text)
    with pytest.raises(SkipMatrixError):
        parse_mtx_and_extract_lcc(mtx_path)


def _make_tar_gz_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeHttpResp:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeHttpResp":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _sample_entry(group: str = "Grp", name: str = "mat") -> MatrixEntry:
    return MatrixEntry(
        group=group,
        name=name,
        nrows=4,
        ncols=4,
        nnz=4,
        is_real=1,
        is_binary=0,
        is_2d3d=0,
        is_spd=0,
        pattern_symmetry=1.0,
        numeric_symmetry=1.0,
        kind="graph",
        pattern_entries=4,
    )


def test_download_and_extract_mtx_retries_corrupt_tar_and_cleans_up(
    tmp_path: Path,
    monkeypatch,
) -> None:
    mtx_bytes = b"%%MatrixMarket matrix coordinate pattern symmetric\n2 2 1\n1 2\n"
    valid_tar = _make_tar_gz_bytes({"mat/mat.mtx": mtx_bytes})
    truncated_tar = valid_tar[: max(10, len(valid_tar) // 2)]

    attempts = 0

    def fake_urlopen(req, timeout=120.0):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return _FakeHttpResp(truncated_tar)
        return _FakeHttpResp(valid_tar)

    monkeypatch.setattr(mm_loader.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(mm_loader.time, "sleep", lambda _s: None)

    out_path = download_and_extract_mtx(_sample_entry(), tmp_path)
    assert attempts == 3
    assert out_path.read_bytes() == mtx_bytes
    assert not (tmp_path / "Grp__mat.tar.gz").exists()
    assert not (tmp_path / "Grp__mat.tar.gz.part").exists()
    assert not (tmp_path / "Grp__mat.mtx.part").exists()


def test_download_and_extract_mtx_exhausts_retries_on_corrupt_tar(
    tmp_path: Path,
    monkeypatch,
) -> None:
    valid_tar = _make_tar_gz_bytes({"mat/mat.mtx": b"%%MatrixMarket matrix coordinate pattern symmetric\n2 2 1\n1 2\n"})
    truncated_tar = valid_tar[: max(8, len(valid_tar) // 3)]
    attempts = 0

    def fake_urlopen(req, timeout=120.0):
        nonlocal attempts
        attempts += 1
        return _FakeHttpResp(truncated_tar)

    monkeypatch.setattr(mm_loader.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(mm_loader.time, "sleep", lambda _s: None)

    with pytest.raises((tarfile.TarError, EOFError, zlib.error)):
        download_and_extract_mtx(_sample_entry(), tmp_path)

    assert attempts == 3
    assert list(tmp_path.glob("*")) == []


def test_download_and_extract_mtx_http_404_and_skip_matrix_no_retry(
    tmp_path: Path,
    monkeypatch,
) -> None:
    attempts = 0

    def fake_404(req, timeout=120.0):
        nonlocal attempts
        attempts += 1
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)

    monkeypatch.setattr(mm_loader.urllib.request, "urlopen", fake_404)
    monkeypatch.setattr(mm_loader.time, "sleep", lambda _s: None)

    with pytest.raises(SkipMatrixError, match="http 404"):
        download_and_extract_mtx(_sample_entry(), tmp_path)
    assert attempts == 1

    no_mtx_tar = _make_tar_gz_bytes({"mat/README.txt": b"no mtx here"})
    attempts = 0

    def fake_no_mtx(req, timeout=120.0):
        nonlocal attempts
        attempts += 1
        return _FakeHttpResp(no_mtx_tar)

    monkeypatch.setattr(mm_loader.urllib.request, "urlopen", fake_no_mtx)
    with pytest.raises(SkipMatrixError, match="no primary mtx"):
        download_and_extract_mtx(_sample_entry(), tmp_path)
    assert attempts == 1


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
        # Excluded by legacy min_edges=1M: nnz = 999,999
        "AGroup,too_small,1000,1000,999999,1,0,0,0,1.0,1.0,2D/3D problem,999999",
        # Excluded by legacy nnz <= 10M check: nnz = 10,000,001, unsymmetric
        "AGroup,too_large,50000,50000,10000001,1,0,0,0,0.0,0.0,2D/3D problem,10000001",
        # Excluded when include_rectangular=False: non-square
        "AGroup,rect,1000,2000,2000000,1,0,0,0,0.0,0.0,rectangular,2000000",
        # Included: middle value, test case-insensitive sorting
        "bGroup,Beta,10000,10000,2500000,1,0,1,1,1.0,0.8,circuit simulation problem,2500000",
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Legacy 1M..10M square filter coverage
    legacy_entries = [
        e
        for e in load_ssstats(
            csv_path,
            refresh=False,
            max_edges=10_000_000,
            min_edges=1_000_000,
            include_rectangular=False,
        )
        if e.nnz <= 10_000_000
    ]
    assert [e.id for e in legacy_entries] == [
        "AGroup/mat_high",
        "bGroup/Beta",
        "ZGroup/mat_low",
    ]

    first = legacy_entries[0]
    assert isinstance(first, MatrixEntry)
    assert first.slug == "AGroup__mat_high"
    assert first.tar_url == "https://sparse.tamu.edu/MM/AGroup/mat_high.tar.gz"
    assert first.page_url == "https://sparse.tamu.edu/AGroup/mat_high"
    assert first.is_binary == 1
    assert first.is_real == 0
    assert first.kind == "directed graph"
    assert not first.is_bipartite
    assert first.estimated_undirected_edges == 7_500_000

    # Default <=100M + rectangular filter includes all 6 rows
    all_entries = load_ssstats(csv_path, refresh=False)
    assert len(all_entries) == 6
    rect = next(e for e in all_entries if e.name == "rect")
    assert rect.is_bipartite
    assert rect.estimated_undirected_edges == 2_000_000


def test_ssstats_100m_prefilter_margin_and_rectangular_flags(tmp_path: Path) -> None:
    csv_path = tmp_path / "ssstats_100m.csv"
    rows = [
        "8",
        "31-Oct-2023 18:12:37",
        # Smallest square graph (nnz=2) -> included
        "Mycielski,mycielskian2,2,2,2,0,1,0,0,1.0,1.0,undirected graph,2",
        # Zero nnz -> excluded by default min_edges=1
        "Empty,zero_nnz,2,2,0,0,1,0,0,1.0,1.0,undirected graph,0",
        # Rectangular bipartite -> included by default, excluded when include_rectangular=False
        "Pajek,IMDB,428440,896308,3782463,0,1,0,0,0.0,0.0,bipartite graph,3782463",
        # Symmetric nnz > 100M with est <= 100M -> included
        "DIMACS10,kron_g500-logn21,2097152,2097152,182082942,0,1,0,0,1.0,1.0,undirected graph,182082942",
        # Borderline nnz > 100M within 1.05x margin (est = 101,074,860 <= 105,000,000) -> included
        "VLSI,vas_stokes_4M,4382246,4382246,131577616,1,0,0,0,0.463647,0.0,semiconductor device problem,131577616",
        # Above 1.05x margin (est = 108,500,000 > 105,000,000) -> excluded
        "FlowIPM22,Spielman_k600,60000000,60000000,217000000,1,0,0,0,1.0,1.0,linear programming,217000000",
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    entries = load_ssstats(csv_path, refresh=False)
    ids = [e.id for e in entries]
    assert ids == [
        "DIMACS10/kron_g500-logn21",
        "Mycielski/mycielskian2",
        "Pajek/IMDB",
        "VLSI/vas_stokes_4M",
    ]

    kron = next(e for e in entries if e.name == "kron_g500-logn21")
    assert kron.estimated_undirected_edges == 91_041_471
    imdb = next(e for e in entries if e.name == "IMDB")
    assert imdb.is_bipartite
    assert imdb.estimated_undirected_edges == 3_782_463

    square_only = load_ssstats(csv_path, refresh=False, include_rectangular=False)
    assert [e.id for e in square_only] == [
        "DIMACS10/kron_g500-logn21",
        "Mycielski/mycielskian2",
        "VLSI/vas_stokes_4M",
    ]


def test_live_ssstats_cache_if_present() -> None:
    live_csv = Path(__file__).resolve().parents[2] / "work" / "cache" / "ssstats.csv"
    if not live_csv.is_file():
        pytest.skip("work/cache/ssstats.csv not yet downloaded")

    entries = load_ssstats(live_csv, refresh=False)
    assert len(entries) >= 2871
    ids = {e.id for e in entries}
    for pid in PILOT_IDS:
        assert pid in ids
    assert any(e.is_bipartite for e in entries)
    for e in entries:
        assert e.nnz >= 1
        limit = int(100_000_000 * 1.05) if e.nnz > 100_000_000 else 100_000_000
        assert e.estimated_undirected_edges <= limit

    # Verify legacy 1M..10M square subset remains exact (330 matrices)
    legacy_330 = [
        e
        for e in load_ssstats(
            live_csv,
            refresh=False,
            max_edges=10_000_000,
            min_edges=1_000_000,
            include_rectangular=False,
        )
        if e.nnz <= 10_000_000
    ]
    assert len(legacy_330) == 330
    for e in legacy_330:
        assert e.nrows == e.ncols
        assert 1_000_000 <= e.nnz <= 10_000_000
