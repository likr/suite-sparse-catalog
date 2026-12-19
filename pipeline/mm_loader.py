"""Streaming SuiteSparse .tar.gz / .mtx loader, LCC extractor, and V1 .bin writer."""

from __future__ import annotations

import gc
import http.client
import os
import posixpath
import re
import struct
import tarfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from pipeline.ssstats import MatrixEntry, USER_AGENT

_CHUNK_BYTES = 1024 * 1024
_PANDAS_CHUNK_ROWS = 2_000_000
_AUX_MTX_RE = re.compile(r"(_coord|_b|_x|_rhs[^/]*)\.mtx$", re.IGNORECASE)
_VALID_FIELDS = frozenset({"real", "integer", "pattern", "complex"})
_VALID_SYMMETRIES = frozenset({"general", "symmetric", "skew-symmetric", "hermitian"})


class SkipMatrixError(Exception):
    """Raised for expected non-graph or degenerate Matrix Market inputs."""


def _is_unsafe_tar_member(member: tarfile.TarInfo) -> bool:
    name = member.name.replace("\\", "/")
    if not name or name.startswith("/"):
        return True
    parts = name.split("/")
    if ".." in parts:
        return True
    if member.issym() or member.islnk():
        linkname = (member.linkname or "").replace("\\", "/")
        if linkname.startswith("/") or ".." in linkname.split("/"):
            return True
    return False


def _select_primary_mtx_member(members: list[tarfile.TarInfo], matrix_name: str) -> tarfile.TarInfo:
    mtx_candidates: list[tarfile.TarInfo] = []
    for member in members:
        if _is_unsafe_tar_member(member):
            raise SkipMatrixError(f"unsafe tar member: {member.name}")
        norm = member.name.replace("\\", "/")
        if norm.lower().endswith(".mtx"):
            if not member.isfile():
                raise SkipMatrixError(f"non-regular mtx member in archive: {member.name}")
            mtx_candidates.append(member)

    if not mtx_candidates:
        raise SkipMatrixError("no primary mtx in archive")

    target_rel = f"{matrix_name}/{matrix_name}.mtx"
    target_rel_lower = target_rel.lower()
    target_base_lower = f"{matrix_name}.mtx".lower()

    for m in mtx_candidates:
        if m.name.replace("\\", "/").lstrip("./") == target_rel:
            return m
    for m in mtx_candidates:
        if m.name.replace("\\", "/").lstrip("./").lower() == target_rel_lower:
            return m
    for m in mtx_candidates:
        base = posixpath.basename(m.name.replace("\\", "/")).lower()
        if base == target_base_lower:
            return m

    non_aux = [
        m
        for m in mtx_candidates
        if not _AUX_MTX_RE.search(posixpath.basename(m.name.replace("\\", "/")))
    ]
    if len(non_aux) == 1:
        return non_aux[0]
    if len(non_aux) == 0:
        raise SkipMatrixError("no primary mtx in archive")
    raise SkipMatrixError("ambiguous primary mtx in archive")


def download_and_extract_mtx(
    entry: MatrixEntry,
    tmp_dir: Path,
    timeout_s: float = 120.0,
) -> Path:
    """
    Stream-download `<entry>.tar.gz`, safely extract only the primary `.mtx`
    to `tmp_dir / f"{entry.slug}.mtx"`, and immediately unlink `.tar.gz`.
    """
    tmp_path = Path(tmp_dir)
    tmp_path.mkdir(parents=True, exist_ok=True)
    tar_part = tmp_path / f"{entry.slug}.tar.gz.part"
    tar_file = tmp_path / f"{entry.slug}.tar.gz"
    mtx_part = tmp_path / f"{entry.slug}.mtx.part"
    mtx_out = tmp_path / f"{entry.slug}.mtx"

    try:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    entry.tar_url,
                    headers={"User-Agent": USER_AGENT},
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    with open(tar_part, "wb") as fp:
                        while True:
                            chunk = resp.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            fp.write(chunk)
                os.replace(tar_part, tar_file)

                with tarfile.open(tar_file, mode="r:gz") as tf:
                    members = tf.getmembers()
                    selected = _select_primary_mtx_member(members, entry.name)
                    src = tf.extractfile(selected)
                    if src is None:
                        raise SkipMatrixError("failed to extract primary mtx member")
                    with src:
                        with open(mtx_part, "wb") as dst:
                            while True:
                                buf = src.read(_CHUNK_BYTES)
                                if not buf:
                                    break
                                dst.write(buf)
                os.replace(mtx_part, mtx_out)
                return mtx_out
            except SkipMatrixError:
                raise
            except urllib.error.HTTPError as exc:
                tar_part.unlink(missing_ok=True)
                tar_file.unlink(missing_ok=True)
                mtx_part.unlink(missing_ok=True)
                if exc.code in (404, 410):
                    raise SkipMatrixError(f"http {exc.code}") from exc
                last_exc = exc
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise
                time.sleep(1.5 * (2**attempt))
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.HTTPException,
                OSError,
                tarfile.TarError,
                EOFError,
                zlib.error,
            ) as exc:
                tar_part.unlink(missing_ok=True)
                tar_file.unlink(missing_ok=True)
                mtx_part.unlink(missing_ok=True)
                last_exc = exc
                if attempt == 2:
                    raise
                time.sleep(1.5 * (2**attempt))

        assert last_exc is not None
        raise last_exc
    finally:
        tar_part.unlink(missing_ok=True)
        tar_file.unlink(missing_ok=True)
        mtx_part.unlink(missing_ok=True)


@numba.njit(cache=True)
def _compute_undirected_degrees(
    eu: np.ndarray,
    ev: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    deg = np.zeros(n_nodes, dtype=np.uint64)
    m = eu.shape[0]
    for k in range(m):
        u = int(eu[k])
        v = int(ev[k])
        deg[u] += 1
        deg[v] += 1
    return deg


@numba.njit(cache=True)
def _fill_undirected_csr(
    eu: np.ndarray,
    ev: np.ndarray,
    cursor: np.ndarray,
    indices: np.ndarray,
) -> None:
    m = eu.shape[0]
    for k in range(m):
        u = int(eu[k])
        v = int(ev[k])
        pu = int(cursor[u])
        indices[pu] = np.uint32(v)
        cursor[u] = np.uint64(pu + 1)
        pv = int(cursor[v])
        indices[pv] = np.uint32(u)
        cursor[v] = np.uint64(pv + 1)


@numba.njit(cache=True)
def _extract_lcc_ascending_bfs(
    n_nodes: int,
    indptr: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """
    Scan connected components via iterative BFS in ascending vertex order `0..n-1`.
    Selects the largest component, breaking ties by smallest minimum original vertex ID,
    and returns `(orig_to_lcc, v_lcc, n_components)` with ascending LCC IDs.
    """
    comp_id = np.full(n_nodes, -1, dtype=np.int32)
    queue = np.empty(n_nodes, dtype=np.int32)

    n_components = 0
    best_comp = -1
    best_size = 0

    for s in range(n_nodes):
        if comp_id[s] != -1:
            continue
        cid = n_components
        n_components += 1
        head = 0
        tail = 0
        comp_id[s] = cid
        queue[tail] = np.int32(s)
        tail += 1
        while head < tail:
            u = int(queue[head])
            head += 1
            start = int(indptr[u])
            end = int(indptr[u + 1])
            for p in range(start, end):
                v = int(indices[p])
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    queue[tail] = np.int32(v)
                    tail += 1
        if tail > best_size:
            best_size = tail
            best_comp = cid

    orig_to_lcc = np.full(n_nodes, -1, dtype=np.int32)
    next_id = 0
    for u in range(n_nodes):
        if comp_id[u] == best_comp:
            orig_to_lcc[u] = np.int32(next_id)
            next_id += 1

    return orig_to_lcc, next_id, n_components


@numba.njit(cache=True)
def _filter_and_renumber_lcc_edges(
    eu: np.ndarray,
    ev: np.ndarray,
    orig_to_lcc: np.ndarray,
) -> np.ndarray:
    m = eu.shape[0]
    e_lcc = 0
    for k in range(m):
        lu = int(orig_to_lcc[int(eu[k])])
        lv = int(orig_to_lcc[int(ev[k])])
        if lu >= 0 and lv >= 0 and lu != lv:
            e_lcc += 1

    out = np.empty((e_lcc, 2), dtype=np.uint32)
    pos = 0
    for k in range(m):
        lu = int(orig_to_lcc[int(eu[k])])
        lv = int(orig_to_lcc[int(ev[k])])
        if lu >= 0 and lv >= 0 and lu != lv:
            if lu < lv:
                out[pos, 0] = np.uint32(lu)
                out[pos, 1] = np.uint32(lv)
            else:
                out[pos, 0] = np.uint32(lv)
                out[pos, 1] = np.uint32(lu)
            pos += 1
    return out


def parse_mtx_and_extract_lcc(mtx_path: Path) -> tuple[int, np.ndarray, int, int]:
    """
    Stream-parse a Matrix Market coordinate file (square unipartite or rectangular bipartite),
    symmetrize and deduplicate edges, extract the largest connected component in ascending
    original vertex order, and return:
    `(v_lcc, lcc_edges_u32_nx2, n_components, sym_edge_count)`.
    """
    path = Path(mtx_path)
    key_chunks: list[np.ndarray | None] = []
    cnt = 0

    with open(path, "r", encoding="latin-1", errors="replace") as fp:
        header_line = ""
        while True:
            raw = fp.readline()
            if not raw:
                break
            stripped = raw.strip()
            if stripped:
                header_line = stripped
                break

        if not header_line:
            raise SkipMatrixError("empty mtx file")

        tokens = header_line.split()
        if len(tokens) < 5 or tokens[0].lower() != "%%matrixmarket" or tokens[1].lower() != "matrix":
            raise SkipMatrixError(f"invalid MatrixMarket header: {header_line!r}")

        fmt = tokens[2].lower()
        field = tokens[3].lower()
        symmetry = tokens[4].lower()

        if fmt != "coordinate":
            raise SkipMatrixError("dense array format")
        if field not in _VALID_FIELDS:
            raise SkipMatrixError(f"unsupported MatrixMarket field: {field}")
        if symmetry not in _VALID_SYMMETRIES:
            raise SkipMatrixError(f"unsupported MatrixMarket symmetry: {symmetry}")

        dim_line = ""
        while True:
            raw = fp.readline()
            if not raw:
                break
            stripped = raw.strip()
            if not stripped or stripped.startswith("%"):
                continue
            dim_line = stripped
            break

        if not dim_line:
            raise SkipMatrixError("missing MatrixMarket dimension line")

        dim_parts = dim_line.split()
        if len(dim_parts) < 3:
            raise SkipMatrixError(f"malformed dimension line: {dim_line!r}")
        try:
            nrows = int(dim_parts[0])
            ncols = int(dim_parts[1])
            nnz_file = int(dim_parts[2])
        except ValueError as exc:
            raise SkipMatrixError(f"malformed dimension values: {dim_line!r}") from exc

        if nrows < 1 or ncols < 1:
            raise SkipMatrixError(f"invalid matrix dimensions: {nrows}x{ncols}")
        if nrows == ncols and nrows < 2:
            raise SkipMatrixError("nrows < 2")
        if nnz_file < 0:
            raise SkipMatrixError("negative nnz header")

        is_rectangular = nrows != ncols
        n_raw = (nrows + ncols) if is_rectangular else nrows
        if n_raw < 2:
            raise SkipMatrixError("vertex count < 2")
        if n_raw >= 2**32:
            raise SkipMatrixError(f"vertex count {n_raw} exceeds uint32 range")

        # Advance past leading blank, whitespace-only, or '%' comment lines so pandas
        # starts directly on the first actual coordinate line (avoiding EmptyDataError).
        while True:
            pos = fp.tell()
            raw = fp.readline()
            if not raw:
                raise SkipMatrixError("no edges after self-loop removal")
            stripped = raw.strip()
            if stripped and not stripped.startswith("%"):
                fp.seek(pos)
                break

        try:
            reader = pd.read_csv(
                fp,
                sep=r"\s+",
                header=None,
                comment="%",
                skip_blank_lines=True,
                usecols=[0, 1],
                dtype={0: np.int64, 1: np.int64},
                chunksize=_PANDAS_CHUNK_ROWS,
                encoding="latin-1",
            )
            for chunk in reader:
                i_col = chunk[0].to_numpy(dtype=np.int64, copy=False)
                j_col = chunk[1].to_numpy(dtype=np.int64, copy=False)
                if i_col.size == 0:
                    continue

                invalid = (i_col < 1) | (i_col > nrows) | (j_col < 1) | (j_col > ncols)
                if np.any(invalid):
                    bad_idx = int(np.flatnonzero(invalid)[0])
                    raise SkipMatrixError(
                        f"coordinate out of bounds: ({int(i_col[bad_idx])}, {int(j_col[bad_idx])}) "
                        f"for {nrows}x{ncols}"
                    )

                if is_rectangular:
                    a_chunk = (i_col - 1).astype(np.uint32, copy=False)
                    b_chunk = (nrows + (j_col - 1)).astype(np.uint32, copy=False)
                else:
                    keep = i_col != j_col
                    if not np.any(keep):
                        continue
                    i_keep = i_col[keep] - 1
                    j_keep = j_col[keep] - 1
                    a_chunk = np.minimum(i_keep, j_keep).astype(np.uint32, copy=False)
                    b_chunk = np.maximum(i_keep, j_keep).astype(np.uint32, copy=False)

                keys_chunk = (a_chunk.astype(np.uint64) << np.uint64(32)) | b_chunk.astype(
                    np.uint64
                )
                key_chunks.append(keys_chunk)
                cnt += int(keys_chunk.size)
        except pd.errors.EmptyDataError as exc:
            if cnt == 0:
                raise SkipMatrixError("no edges after self-loop removal") from exc
        except (pd.errors.ParserError, ValueError, OverflowError) as exc:
            raise SkipMatrixError(f"malformed coordinate indices: {exc}") from exc

    if cnt == 0:
        raise SkipMatrixError("no edges after self-loop removal")

    if len(key_chunks) == 1:
        first_chunk = key_chunks[0]
        assert first_chunk is not None
        keys = first_chunk
        key_chunks.clear()
        del first_chunk
    else:
        keys = np.empty(cnt, dtype=np.uint64)
        offset = 0
        for idx in range(len(key_chunks)):
            kc = key_chunks[idx]
            assert kc is not None
            key_chunks[idx] = None
            n_kc = int(kc.size)
            keys[offset : offset + n_kc] = kc
            offset += n_kc
        del kc
    del key_chunks

    keys.sort()
    mask = np.empty(keys.size, dtype=bool)
    mask[0] = True
    if keys.size > 1:
        np.not_equal(keys[1:], keys[:-1], out=mask[1:])
    uniq = keys[mask]
    del keys, mask

    eu = (uniq >> np.uint64(32)).astype(np.uint32)
    ev = (uniq & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    del uniq

    sym_edge_count = int(eu.size)
    if sym_edge_count == 0:
        raise SkipMatrixError("no edges after self-loop removal")

    deg = _compute_undirected_degrees(eu, ev, n_raw)
    indptr = np.empty(n_raw + 1, dtype=np.uint64)
    indptr[0] = np.uint64(0)
    np.cumsum(deg, dtype=np.uint64, out=indptr[1:])
    del deg

    indices = np.empty(int(indptr[n_raw]), dtype=np.uint32)
    cursor = indptr[:-1].copy()
    _fill_undirected_csr(eu, ev, cursor, indices)
    del cursor

    orig_to_lcc, v_lcc, n_components = _extract_lcc_ascending_bfs(n_raw, indptr, indices)
    del indptr, indices

    if v_lcc < 2:
        del eu, ev, orig_to_lcc
        gc.collect()
        raise SkipMatrixError("lcc vertices < 2")

    lcc_edges = _filter_and_renumber_lcc_edges(eu, ev, orig_to_lcc)
    del eu, ev, orig_to_lcc

    if lcc_edges.shape[0] == 0:
        gc.collect()
        raise SkipMatrixError("no edges in lcc")

    # Monotonic ascending renumbering preserves sorted (a, b) order; verify/ensure lexicographic order.
    if lcc_edges.shape[0] > 1:
        packed = (lcc_edges[:, 0].astype(np.uint64) << np.uint64(32)) | lcc_edges[:, 1].astype(
            np.uint64
        )
        if not bool(np.all(packed[:-1] < packed[1:])):
            packed.sort()
            p_mask = np.empty(packed.size, dtype=bool)
            p_mask[0] = True
            np.not_equal(packed[1:], packed[:-1], out=p_mask[1:])
            packed_uniq = packed[p_mask]
            del p_mask
            lcc_edges = np.empty((packed_uniq.size, 2), dtype=np.uint32)
            lcc_edges[:, 0] = (packed_uniq >> np.uint64(32)).astype(np.uint32)
            lcc_edges[:, 1] = (packed_uniq & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            del packed_uniq
        del packed

    gc.collect()
    return int(v_lcc), np.ascontiguousarray(lcc_edges, dtype=np.uint32), int(n_components), sym_edge_count


def write_edge_bin_v1(bin_path: Path, v_lcc: int, lcc_edges: np.ndarray) -> None:
    """Write an undirected simple edge list in egraph-next V1 little-endian binary format."""
    edges = np.asarray(lcc_edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype != np.uint32:
        raise ValueError(
            f"Expected uint32 (E, 2) lcc_edges, got shape={edges.shape}, dtype={edges.dtype}"
        )
    if not (0 <= int(v_lcc) < 2**32):
        raise ValueError(f"v_lcc out of uint32 range: {v_lcc}")
    e_lcc = int(edges.shape[0])
    if not (0 <= e_lcc < 2**32):
        raise ValueError(f"e_lcc out of uint32 range: {e_lcc}")

    out_path = Path(bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fp:
        fp.write(struct.pack("<II", int(v_lcc), e_lcc))
        np.ascontiguousarray(edges, dtype="<u4").tofile(fp)
