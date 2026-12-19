"""Streaming end-to-end orchestrator for SuiteSparse layout & WebP generation."""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from pipeline.mm_loader import (
    SkipMatrixError,
    download_and_extract_mtx,
    parse_mtx_and_extract_lcc,
    write_edge_bin_v1,
)
from pipeline.renderer import EGRAPH_RENDER_BIN, render_graph_webp_gpu
from pipeline.ssstats import PILOT_IDS, MatrixEntry, load_ssstats

METAL_BENCH_BIN = Path(
    os.environ.get(
        "METAL_BENCH_BIN",
        str(Path.home() / "egraph-next" / "target" / "release" / "metal_ooc_bench"),
    )
)
STREAM_MTX_TO_OOC_BIN = Path(
    os.environ.get(
        "STREAM_MTX_TO_OOC_BIN",
        str(Path.home() / "egraph-next" / "target" / "release" / "stream_mtx_to_ooc"),
    )
)

WORK_DIR = _REPO_ROOT / "work"
CACHE_CSV_PATH = WORK_DIR / "cache" / "ssstats.csv"
TMP_DIR = WORK_DIR / "tmp"
COORDS_DIR = WORK_DIR / "coords"
TELEMETRY_DIR = WORK_DIR / "telemetry"
MANIFEST_PATH = WORK_DIR / "manifest.jsonl"
FULL_WEBP_DIR = _REPO_ROOT / "web" / "public" / "images" / "full"
THUMB_WEBP_DIR = _REPO_ROOT / "web" / "public" / "images" / "thumbs"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_latest_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not manifest_path.exists():
        return latest
    with open(manifest_path, "r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            mat_id = rec.get("id")
            if isinstance(mat_id, str) and mat_id:
                latest[mat_id] = rec
    return latest


def _append_manifest(manifest_path: Path, record: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, allow_nan=False) + "\n"
    with open(manifest_path, "a", encoding="utf-8") as fp:
        fp.write(line)
        fp.flush()


def _is_valid_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _should_skip_on_resume(
    entry: MatrixEntry,
    latest_rec: dict[str, Any] | None,
    retry_skipped: bool,
) -> bool:
    if latest_rec is None:
        return False
    status = latest_rec.get("status")
    if status == "ok":
        return (
            _is_valid_nonempty_file(FULL_WEBP_DIR / f"{entry.slug}.webp")
            and _is_valid_nonempty_file(THUMB_WEBP_DIR / f"{entry.slug}.webp")
            and _is_valid_nonempty_file(COORDS_DIR / f"{entry.slug}.npy")
            and _is_valid_nonempty_file(TELEMETRY_DIR / f"{entry.slug}.json")
        )
    if status == "skipped":
        return not retry_skipped
    return False


def _cleanup_slug_tmp(tmp_dir: Path, slug: str) -> None:
    if not tmp_dir.exists():
        return
    for pattern in (f"{slug}.*", f".{slug}.*"):
        for path in tmp_dir.glob(pattern):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def estimate_deg_tether_peak_bytes(v_lcc: int, e_lcc: int, k2: int = 32) -> int:
    """
    Estimate peak unified-memory bytes for in-core `deg-tether` (`k2=32`, `f32` weights),
    matching `egraph-next`'s `estimate_12hop_cevr_dt_peak_bytes` plus `piv_dists` (`64 * V * u16`)
    and `coords` (`V * [f32; 2]`).
    """
    n = int(v_lcc)
    m = int(e_lcc)
    k2_i = int(k2)
    csr_bytes = (n + 1) * 8 + m * 8
    tether_bytes = csr_bytes + m * 12
    e_dir = m * 2 + n * k2_i
    aff_build_peak = csr_bytes + e_dir * 22 + n * 12
    e_sym_est = m * 2 + n * k2_i * 2
    sell_peak = e_sym_est * 14 + n * 32 + tether_bytes
    piv_dists_bytes = 64 * n * 2
    coords_bytes = 8 * n
    return max(aff_build_peak, sell_peak) + piv_dists_bytes + coords_bytes


def _select_execution_tier(
    v_lcc: int,
    e_lcc: int,
    incore_limit_bytes: int,
) -> Literal["deg-tether-incore", "multilevel-ooc"]:
    if estimate_deg_tether_peak_bytes(v_lcc, e_lcc, k2=32) <= incore_limit_bytes:
        return "deg-tether-incore"
    return "multilevel-ooc"


def _build_metal_cmd(bin_path: Path, coords_path: Path, telemetry_path: Path) -> list[str]:
    return [
        str(METAL_BENCH_BIN),
        "--backend",
        "metal",
        "--residency",
        "in-core",
        "--method",
        "deg-tether",
        "--repulsion-kernel",
        "cauchy",
        "--anchor-pivots",
        "0",
        "--bsm-warm-iters",
        "0",
        "--dog-beta",
        "0.0",
        "--k2",
        "32",
        "--spring-1hop",
        "0.18",
        "--coercive-1hop",
        "0.04",
        "--tether-deg-exp",
        "2.0",
        "--lr-divisor",
        "2.0",
        "--iters",
        "2000",
        "--seed",
        "42",
        "--bridge-reattach",
        "--bridge-stretch-ratio",
        "2.5",
        "--bridge-max-scale-span-frac",
        "0.02",
        "--refine-rounds",
        "2",
        "--refine-fp-policy",
        "density-capped",
        "--refine-density-cap-mult",
        "2.0",
        "--graph-component-scope",
        "lcc",
        "--main-weight-format",
        "f32",
        "--skip-eval",
        "--input",
        str(bin_path),
        "--out-npy",
        str(coords_path),
        "--out-json",
        str(telemetry_path),
    ]


def _build_stream_ooc_cmd(
    bin_path: Path,
    egooc_path: Path,
    *,
    disk_floor_gib: float = 10.0,
) -> list[str]:
    return [
        str(STREAM_MTX_TO_OOC_BIN),
        "--input",
        str(bin_path),
        "--input-format",
        "bin",
        "--format",
        "egooc-varint",
        "--disk-floor-gib",
        str(float(disk_floor_gib)),
        "--output",
        str(egooc_path),
    ]


def _build_metal_ooc_multilevel_cmd(
    egooc_path: Path,
    coords_path: Path,
    telemetry_path: Path,
    *,
    disk_floor_gib: float = 10.0,
) -> list[str]:
    return [
        str(METAL_BENCH_BIN),
        "--backend",
        "metal",
        "--residency",
        "ooc",
        "--method",
        "multilevel",
        "--repulsion-kernel",
        "cauchy",
        "--k2",
        "32",
        "--lr-divisor",
        "2.0",
        "--iters",
        "120",
        "--refine-rounds",
        "2",
        "--refine-fp-policy",
        "density-capped",
        "--refine-density-cap-mult",
        "2.0",
        "--ooc-refine-strategy",
        "streaming-16bpn",
        "--ooc-anchor-strategy",
        "disk-stream",
        "--disk-floor-gib",
        str(float(disk_floor_gib)),
        "--graph-component-scope",
        "lcc",
        "--seed",
        "42",
        "--skip-eval",
        "--input",
        str(egooc_path),
        "--out-npy",
        str(coords_path),
        "--out-json",
        str(telemetry_path),
    ]


def _process_single_matrix(
    entry: MatrixEntry,
    *,
    render_backend: str = "gpu",
    max_edges: int = 100_000_000,
    incore_ram_limit_gib: float = 14.0,
    bench_timeout_s: int = 3600,
    min_free_gib: float = 10.0,
    gpu_max_nodes: int | None = None,
) -> dict[str, Any]:
    t_total_start = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    COORDS_DIR.mkdir(parents=True, exist_ok=True)
    TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
    FULL_WEBP_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_WEBP_DIR.mkdir(parents=True, exist_ok=True)

    _cleanup_slug_tmp(TMP_DIR, entry.slug)

    bin_path = TMP_DIR / f"{entry.slug}.bin"
    egooc_path = TMP_DIR / f"{entry.slug}.egooc"
    coords_path = COORDS_DIR / f"{entry.slug}.npy"
    telemetry_path = TELEMETRY_DIR / f"{entry.slug}.json"
    full_webp_path = FULL_WEBP_DIR / f"{entry.slug}.webp"
    thumb_webp_path = THUMB_WEBP_DIR / f"{entry.slug}.webp"

    mtx_path: Path | None = None
    lcc_edges: np.ndarray | None = None
    coords: np.ndarray | None = None

    sym_edges_raw: int | None = None
    v_lcc: int | None = None
    e_lcc: int | None = None
    raw_components: int | None = None
    tier: Literal["deg-tether-incore", "multilevel-ooc"] | None = None

    try:
        t0 = time.perf_counter()
        mtx_path = download_and_extract_mtx(entry, TMP_DIR)
        t_download = time.perf_counter() - t0

        t0 = time.perf_counter()
        try:
            v_lcc, lcc_edges, raw_components, sym_edges_raw = parse_mtx_and_extract_lcc(mtx_path)
        finally:
            if mtx_path is not None:
                mtx_path.unlink(missing_ok=True)
        e_lcc = int(lcc_edges.shape[0])
        if e_lcc > max_edges:
            del lcc_edges
            lcc_edges = None
            gc.collect()
            raise SkipMatrixError(f"e_lcc={e_lcc} exceeds max_edges={max_edges}")

        write_edge_bin_v1(bin_path, v_lcc, lcc_edges)
        # Release the Python edge array early; both metal_ooc_bench and egraph_render read bin_path directly.
        del lcc_edges
        lcc_edges = None
        gc.collect()
        t_parse = time.perf_counter() - t0

        incore_limit_bytes = int(max(incore_ram_limit_gib, 0.0) * (1024**3))
        tier = _select_execution_tier(v_lcc, e_lcc, incore_limit_bytes)

        t0 = time.perf_counter()
        sub_env = os.environ.copy()
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            sub_env[var] = "1"

        if tier == "deg-tether-incore":
            cmd = _build_metal_cmd(bin_path, coords_path, telemetry_path)
            proc = subprocess.run(
                cmd,
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=bench_timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                raise RuntimeError(f"metal_ooc_bench exited with code {proc.returncode}: {err_tail}")
        else:
            try:
                stream_cmd = _build_stream_ooc_cmd(
                    bin_path,
                    egooc_path,
                    disk_floor_gib=min_free_gib,
                )
                stream_proc = subprocess.run(
                    stream_cmd,
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    timeout=bench_timeout_s,
                    check=False,
                )
                if stream_proc.returncode != 0:
                    err_tail = (stream_proc.stderr or stream_proc.stdout or "").strip()[-800:]
                    raise RuntimeError(
                        f"stream_mtx_to_ooc exited with code {stream_proc.returncode}: {err_tail}"
                    )

                cmd = _build_metal_ooc_multilevel_cmd(
                    egooc_path,
                    coords_path,
                    telemetry_path,
                    disk_floor_gib=min_free_gib,
                )
                proc = subprocess.run(
                    cmd,
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    timeout=bench_timeout_s,
                    check=False,
                )
                if proc.returncode != 0:
                    err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                    raise RuntimeError(
                        f"metal_ooc_bench exited with code {proc.returncode}: {err_tail}"
                    )
            finally:
                egooc_path.unlink(missing_ok=True)
        t_metal = time.perf_counter() - t0

        if not coords_path.is_file() or not telemetry_path.is_file():
            raise RuntimeError("metal_ooc_bench did not produce expected coords/telemetry outputs")

        coords = np.load(coords_path, allow_pickle=False)
        if coords.shape != (v_lcc, 2):
            raise RuntimeError(f"coords shape mismatch: expected {(v_lcc, 2)}, got {coords.shape}")
        if not bool(np.all(np.isfinite(coords))):
            raise RuntimeError("coords contain non-finite values")
        del coords
        coords = None

        effective_render_backend = render_backend
        if (
            render_backend == "gpu"
            and gpu_max_nodes is not None
            and v_lcc > gpu_max_nodes
        ):
            effective_render_backend = "cpu"

        t0 = time.perf_counter()
        try:
            render_stats = render_graph_webp_gpu(
                bin_path,
                coords_path,
                full_webp_path,
                thumb_webp_path,
                backend=effective_render_backend,
            )
        finally:
            bin_path.unlink(missing_ok=True)
        t_render = time.perf_counter() - t0

        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
        metal_telemetry = {
            "load_ms": float(telemetry.get("load_ms", 0.0)),
            "prep_ms": float(telemetry.get("prep_ms", 0.0)),
            "gpu_pack_ms": float(telemetry.get("gpu_pack_ms", 0.0)),
            "opt_ms": float(telemetry.get("opt_ms", 0.0)),
            "refine_ms": float(telemetry.get("refine_ms", 0.0)),
            "total_ms": float(telemetry.get("total_ms", 0.0)),
            "peak_host_prep_bytes": int(telemetry.get("peak_host_prep_bytes", 0)),
            "metal_allocated_bytes": int(telemetry.get("metal_allocated_bytes", 0)),
        }
        t_total = time.perf_counter() - t_total_start

        return {
            "id": entry.id,
            "slug": entry.slug,
            "group": entry.group,
            "name": entry.name,
            "status": "ok",
            "reason": None,
            "timestamp": _utc_now_iso(),
            "nrows": entry.nrows,
            "ncols": entry.ncols,
            "nnz_raw": entry.nnz,
            "kind": entry.kind,
            "sym_edges_raw": sym_edges_raw,
            "v_lcc": v_lcc,
            "e_lcc": e_lcc,
            "raw_components": raw_components,
            "execution_tier": tier,
            "timings_s": {
                "download": round(t_download, 3),
                "parse_lcc": round(t_parse, 3),
                "metal_rntsnet": round(t_metal, 3),
                "render_webp": round(t_render, 3),
                "total": round(t_total, 3),
            },
            "metal_telemetry": metal_telemetry,
            "render_stats": {
                "u_canvas": round(float(render_stats["u_canvas"]), 6),
                "dr_rho": round(float(render_stats["dr_rho"]), 6),
                "clipped_outliers": int(render_stats["clipped_outliers"]),
                "active_pixels": int(render_stats["active_pixels"]),
                "rare_pixels": int(render_stats["rare_pixels"]),
                "full_bytes": int(render_stats["full_bytes"]),
                "thumb_bytes": int(render_stats["thumb_bytes"]),
                "backend": str(render_stats.get("backend", effective_render_backend)),
                "timings_ms": render_stats.get("timings_ms"),
            },
        }
    except SkipMatrixError as exc:
        reason = str(exc).strip() or "skipped"
        return {
            "id": entry.id,
            "slug": entry.slug,
            "group": entry.group,
            "name": entry.name,
            "status": "skipped",
            "reason": reason,
            "timestamp": _utc_now_iso(),
            "nrows": entry.nrows,
            "ncols": entry.ncols,
            "nnz_raw": entry.nnz,
            "kind": entry.kind,
            "sym_edges_raw": sym_edges_raw,
            "v_lcc": v_lcc,
            "e_lcc": e_lcc,
            "raw_components": raw_components,
            "timings_s": None,
            "metal_telemetry": None,
            "render_stats": None,
        }
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}".strip()
        return {
            "id": entry.id,
            "slug": entry.slug,
            "group": entry.group,
            "name": entry.name,
            "status": "failed",
            "reason": reason,
            "timestamp": _utc_now_iso(),
            "nrows": entry.nrows,
            "ncols": entry.ncols,
            "nnz_raw": entry.nnz,
            "kind": entry.kind,
            "sym_edges_raw": sym_edges_raw,
            "v_lcc": v_lcc,
            "e_lcc": e_lcc,
            "raw_components": raw_components,
            "timings_s": None,
            "metal_telemetry": None,
            "render_stats": None,
        }
    finally:
        _cleanup_slug_tmp(TMP_DIR, entry.slug)
        del lcc_edges, coords
        gc.collect()


def _select_entries(
    all_entries: list[MatrixEntry],
    *,
    pilot: bool,
    matrices: list[str] | None,
) -> list[MatrixEntry]:
    by_id = {e.id: e for e in all_entries}
    if matrices:
        selected: list[MatrixEntry] = []
        missing: list[str] = []
        for mat_id in matrices:
            if mat_id in by_id:
                selected.append(by_id[mat_id])
            else:
                missing.append(mat_id)
        if missing:
            raise ValueError(f"Unknown matrix IDs not in ssstats selection: {missing}")
        return selected
    if pilot:
        selected = []
        missing = []
        for mat_id in PILOT_IDS:
            if mat_id in by_id:
                selected.append(by_id[mat_id])
            else:
                missing.append(mat_id)
        if missing:
            raise ValueError(f"Pilot IDs not found in ssstats selection: {missing}")
        return selected
    return all_entries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Streaming SuiteSparse <=100M-edge layout & WebP catalog generator."
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Process only the 5 pilot matrices.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N pending matrices.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip matrices already marked ok (with valid artifacts) or skipped in manifest.jsonl.",
    )
    parser.add_argument(
        "--retry-skipped",
        action="store_true",
        help="When used with --resume, also retry previously skipped matrices.",
    )
    parser.add_argument(
        "--matrices",
        nargs="+",
        default=None,
        help="Process specific <Group>/<Name> matrix IDs.",
    )
    parser.add_argument(
        "--refresh-ssstats",
        action="store_true",
        help="Re-download ssstats.csv even if cached.",
    )
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=10.0,
        help="Abort cleanly with exit code 2 if free disk space drops below this threshold (GiB).",
    )
    parser.add_argument(
        "--render-backend",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Rust egraph_render backend (`gpu` via wgpu default, or `cpu` reference).",
    )
    parser.add_argument(
        "--max-edges",
        type=int,
        default=100_000_000,
        help="Maximum undirected LCC edges (e_lcc) allowed per matrix (default: 100,000,000).",
    )
    parser.add_argument(
        "--incore-ram-limit-gib",
        type=float,
        default=14.0,
        help="Estimated deg-tether peak RAM ceiling (GiB) before routing to OOC multilevel (default: 14.0).",
    )
    parser.add_argument(
        "--bench-timeout-s",
        type=int,
        default=3600,
        help="Timeout in seconds for stream_mtx_to_ooc / metal_ooc_bench subprocesses (default: 3600).",
    )
    rect_group = parser.add_mutually_exclusive_group()
    rect_group.add_argument(
        "--include-rectangular",
        dest="include_rectangular",
        action="store_true",
        default=True,
        help="Include rectangular matrices as bipartite graphs (default).",
    )
    rect_group.add_argument(
        "--square-only",
        dest="include_rectangular",
        action="store_false",
        help="Process only square matrices (exclude rectangular matrices).",
    )
    parser.add_argument(
        "--order",
        choices=("default", "asc-nnz", "desc-nnz"),
        default="default",
        help="Execution ordering over selected entries (default, asc-nnz, or desc-nnz).",
    )
    parser.add_argument(
        "--gpu-max-nodes",
        type=int,
        default=None,
        help="Explicit v_lcc ceiling for egraph_render --backend gpu; larger graphs route explicitly to --backend cpu.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Zero-based shard index for partitioned execution (default: 0).",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="Total number of shards (default: 1; do not run >1 concurrently on 24 GiB kagu).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.limit is not None and args.limit < 0:
        print("--limit must be non-negative", file=sys.stderr)
        return 1
    if args.max_edges < 1:
        print("--max-edges must be >= 1", file=sys.stderr)
        return 1
    if not math.isfinite(args.incore_ram_limit_gib) or args.incore_ram_limit_gib <= 0.0:
        print("--incore-ram-limit-gib must be finite and > 0", file=sys.stderr)
        return 1
    if args.bench_timeout_s < 1:
        print("--bench-timeout-s must be >= 1", file=sys.stderr)
        return 1
    if not math.isfinite(args.min_free_gib) or args.min_free_gib < 0.0:
        print("--min-free-gib must be finite and >= 0", file=sys.stderr)
        return 1
    if args.gpu_max_nodes is not None and args.gpu_max_nodes < 0:
        print("--gpu-max-nodes must be non-negative", file=sys.stderr)
        return 1
    if args.shard_count < 1 or not (0 <= args.shard_index < args.shard_count):
        print(
            f"invalid shard configuration: index={args.shard_index} count={args.shard_count}",
            file=sys.stderr,
        )
        return 1

    if not METAL_BENCH_BIN.is_file():
        print(f"metal_ooc_bench binary not found at {METAL_BENCH_BIN}", file=sys.stderr)
        return 1

    if not STREAM_MTX_TO_OOC_BIN.is_file():
        print(f"stream_mtx_to_ooc binary not found at {STREAM_MTX_TO_OOC_BIN}", file=sys.stderr)
        return 1

    if not EGRAPH_RENDER_BIN.is_file():
        print(f"egraph_render binary not found at {EGRAPH_RENDER_BIN}", file=sys.stderr)
        return 1

    all_entries = load_ssstats(
        CACHE_CSV_PATH,
        refresh=args.refresh_ssstats,
        max_edges=args.max_edges,
        include_rectangular=args.include_rectangular,
    )
    selected = _select_entries(all_entries, pilot=args.pilot, matrices=args.matrices)

    if args.order == "asc-nnz":
        selected = sorted(
            selected,
            key=lambda e: (e.nnz, e.group.lower(), e.name.lower(), e.group, e.name),
        )
    elif args.order == "desc-nnz":
        selected = sorted(
            selected,
            key=lambda e: (-e.nnz, e.group.lower(), e.name.lower(), e.group, e.name),
        )

    if args.shard_count > 1:
        selected = [
            e
            for idx, e in enumerate(selected)
            if (idx % args.shard_count) == args.shard_index
        ]

    latest_manifest = _load_latest_manifest(MANIFEST_PATH) if args.resume else {}
    pending: list[MatrixEntry] = []
    for entry in selected:
        if args.resume and _should_skip_on_resume(
            entry, latest_manifest.get(entry.id), args.retry_skipped
        ):
            continue
        pending.append(entry)

    if args.limit is not None:
        pending = pending[: args.limit]

    print(
        f"[catalog] selected={len(selected)} pending={len(pending)} "
        f"(resume={args.resume}, order={args.order}, min_free_gib={args.min_free_gib:.2f}, "
        f"max_edges={args.max_edges}, incore_ram_limit_gib={args.incore_ram_limit_gib:.1f})",
        flush=True,
    )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    min_free_bytes = int(max(args.min_free_gib, 0.0) * (1024**3))
    n_ok = 0
    n_skipped = 0
    n_failed = 0

    for idx, entry in enumerate(pending, start=1):
        free_bytes = shutil.disk_usage(WORK_DIR).free
        if free_bytes < min_free_bytes:
            free_gib = free_bytes / float(1024**3)
            print(
                f"[catalog] aborting: free disk space {free_gib:.2f} GiB < "
                f"{args.min_free_gib:.2f} GiB threshold",
                file=sys.stderr,
                flush=True,
            )
            return 2

        print(
            f"[{idx}/{len(pending)}] processing {entry.id} "
            f"(nrows={entry.nrows}, ncols={entry.ncols}, nnz={entry.nnz}) ...",
            flush=True,
        )
        record = _process_single_matrix(
            entry,
            render_backend=args.render_backend,
            max_edges=args.max_edges,
            incore_ram_limit_gib=args.incore_ram_limit_gib,
            bench_timeout_s=args.bench_timeout_s,
            min_free_gib=args.min_free_gib,
            gpu_max_nodes=args.gpu_max_nodes,
        )
        _append_manifest(MANIFEST_PATH, record)

        status = record["status"]
        if status == "ok":
            n_ok += 1
            timings = record["timings_s"]
            print(
                f"  -> ok (v_lcc={record['v_lcc']}, e_lcc={record['e_lcc']}, "
                f"tier={record.get('execution_tier')}, total={timings['total']:.2f}s)",
                flush=True,
            )
        elif status == "skipped":
            n_skipped += 1
            print(f"  -> skipped ({record['reason']})", flush=True)
        else:
            n_failed += 1
            print(f"  -> failed ({record['reason']})", file=sys.stderr, flush=True)

    print(
        f"[catalog] finished: ok={n_ok} skipped={n_skipped} failed={n_failed}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
