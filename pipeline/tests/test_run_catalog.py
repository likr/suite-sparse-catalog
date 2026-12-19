"""Unit tests for pipeline.run_catalog command construction, routing, and CLI guards."""

from __future__ import annotations

import json
import subprocess
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

import pipeline.run_catalog as rc
from pipeline.ssstats import MatrixEntry


def test_build_metal_cmd_uses_upgraded_quality_flags(tmp_path: Path) -> None:
    bin_path = tmp_path / "g.bin"
    coords_path = tmp_path / "g.npy"
    tel_path = tmp_path / "g.json"
    cmd = rc._build_metal_cmd(bin_path, coords_path, tel_path)

    assert "--method" in cmd and cmd[cmd.index("--method") + 1] == "deg-tether"
    assert "--repulsion-kernel" in cmd and cmd[cmd.index("--repulsion-kernel") + 1] == "cauchy"
    assert "--anchor-pivots" in cmd and cmd[cmd.index("--anchor-pivots") + 1] == "0"
    assert "--bsm-warm-iters" in cmd and cmd[cmd.index("--bsm-warm-iters") + 1] == "0"
    assert "--dog-beta" in cmd and cmd[cmd.index("--dog-beta") + 1] == "0.0"
    assert "--k2" in cmd and cmd[cmd.index("--k2") + 1] == "32"
    assert "--spring-1hop" in cmd and cmd[cmd.index("--spring-1hop") + 1] == "0.18"
    assert "--coercive-1hop" in cmd and cmd[cmd.index("--coercive-1hop") + 1] == "0.04"
    assert "--tether-deg-exp" in cmd and cmd[cmd.index("--tether-deg-exp") + 1] == "2.0"
    assert "--lr-divisor" in cmd and cmd[cmd.index("--lr-divisor") + 1] == "2.0"
    assert "--iters" in cmd and cmd[cmd.index("--iters") + 1] == "2000"
    assert "--bridge-reattach" in cmd
    assert (
        "--bridge-stretch-ratio" in cmd
        and cmd[cmd.index("--bridge-stretch-ratio") + 1] == "2.5"
    )
    assert (
        "--bridge-max-scale-span-frac" in cmd
        and cmd[cmd.index("--bridge-max-scale-span-frac") + 1] == "0.02"
    )
    assert "--refine-rounds" in cmd and cmd[cmd.index("--refine-rounds") + 1] == "2"
    assert (
        "--refine-fp-policy" in cmd
        and cmd[cmd.index("--refine-fp-policy") + 1] == "density-capped"
    )
    assert (
        "--refine-density-cap-mult" in cmd
        and cmd[cmd.index("--refine-density-cap-mult") + 1] == "2.0"
    )
    assert "--skip-eval" in cmd
    assert cmd[cmd.index("--input") + 1] == str(bin_path)
    assert cmd[cmd.index("--out-npy") + 1] == str(coords_path)
    assert cmd[cmd.index("--out-json") + 1] == str(tel_path)


def test_main_fails_fast_when_render_binary_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rc, "EGRAPH_RENDER_BIN", tmp_path / "missing_egraph_render")
    code = rc.main(["--pilot", "--limit", "0"])
    assert code == 1


def test_process_single_matrix_cpu_render_backend_e2e(tmp_path: Path, monkeypatch) -> None:
    """Exercise run_catalog._process_single_matrix end-to-end with render_backend='cpu'."""
    from pipeline.ssstats import MatrixEntry

    mtx_src = tmp_path / "src.mtx"
    # 12-node cycle + bridge + 3-clique
    edges = [(i, (i % 12) + 1) for i in range(1, 13)] + [(1, 13), (13, 14), (14, 15), (13, 15)]
    lines = [
        "%%MatrixMarket matrix coordinate pattern symmetric",
        f"15 15 {len(edges)}",
        *[f"{u} {v}" for u, v in edges],
    ]
    mtx_src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def fake_download(entry: MatrixEntry, tmp_dir: Path) -> Path:
        dst = tmp_dir / f"{entry.slug}.mtx"
        dst.write_text(mtx_src.read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    orig_build = rc._build_metal_cmd

    def fast_cmd(bin_path: Path, coords_path: Path, telemetry_path: Path) -> list[str]:
        cmd = orig_build(bin_path, coords_path, telemetry_path)
        cmd[cmd.index("--backend") + 1] = "cpu"
        cmd[cmd.index("--iters") + 1] = "15"
        return cmd

    monkeypatch.setattr(rc, "download_and_extract_mtx", fake_download)
    monkeypatch.setattr(rc, "_build_metal_cmd", fast_cmd)
    monkeypatch.setattr(rc, "TMP_DIR", tmp_path / "tmp")
    monkeypatch.setattr(rc, "COORDS_DIR", tmp_path / "coords")
    monkeypatch.setattr(rc, "TELEMETRY_DIR", tmp_path / "telemetry")
    monkeypatch.setattr(rc, "FULL_WEBP_DIR", tmp_path / "full")
    monkeypatch.setattr(rc, "THUMB_WEBP_DIR", tmp_path / "thumbs")

    entry = MatrixEntry(
        group="Synth",
        name="toy_cpu",
        nrows=15,
        ncols=15,
        nnz=len(edges),
        is_real=1,
        is_binary=1,
        is_2d3d=0,
        is_spd=0,
        pattern_symmetry=1.0,
        numeric_symmetry=1.0,
        kind="synthetic",
        pattern_entries=len(edges),
    )
    rec = rc._process_single_matrix(entry, render_backend="cpu")
    assert rec["status"] == "ok", rec.get("reason")
    assert rec["render_stats"]["backend"] == "cpu"
    assert (tmp_path / "full" / "Synth__toy_cpu.webp").is_file()
    assert (tmp_path / "thumbs" / "Synth__toy_cpu.webp").is_file()
    assert not list((tmp_path / "tmp").glob("*")), "all temporary files must be cleaned up"


def _make_entry(
    group: str = "Synth",
    name: str = "toy",
    nrows: int = 15,
    ncols: int = 15,
    nnz: int = 16,
) -> MatrixEntry:
    return MatrixEntry(
        group=group,
        name=name,
        nrows=nrows,
        ncols=ncols,
        nnz=nnz,
        is_real=1,
        is_binary=1,
        is_2d3d=0,
        is_spd=0,
        pattern_symmetry=1.0 if nrows == ncols else 0.0,
        numeric_symmetry=1.0 if nrows == ncols else 0.0,
        kind="synthetic",
        pattern_entries=nnz,
    )


def _write_toy_cycle_mtx(path: Path, n: int = 15) -> Path:
    edges = [(i, (i % n) + 1) for i in range(1, n + 1)]
    lines = [
        "%%MatrixMarket matrix coordinate pattern symmetric",
        f"{n} {n} {len(edges)}",
        *[f"{u} {v}" for u, v in edges],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_estimate_deg_tether_peak_bytes_and_tier_routing() -> None:
    limit_14_gib = int(14.0 * (1024**3))

    est_10m = rc.estimate_deg_tether_peak_bytes(10_000_000, 20_000_000, k2=32)
    assert est_10m < 11 * (1024**3)
    assert rc._select_execution_tier(10_000_000, 20_000_000, limit_14_gib) == "deg-tether-incore"

    est_14m = rc.estimate_deg_tether_peak_bytes(14_000_000, 20_000_000, k2=32)
    assert est_14m > limit_14_gib
    assert rc._select_execution_tier(14_000_000, 20_000_000, limit_14_gib) == "multilevel-ooc"

    assert rc._select_execution_tier(68_863_315, 71_707_480, limit_14_gib) == "multilevel-ooc"


def test_build_stream_ooc_and_multilevel_ooc_cmds(tmp_path: Path) -> None:
    bin_path = tmp_path / "g.bin"
    egooc_path = tmp_path / "g.egooc"
    coords_path = tmp_path / "g.npy"
    tel_path = tmp_path / "g.json"

    stream_cmd = rc._build_stream_ooc_cmd(bin_path, egooc_path, disk_floor_gib=10.0)
    assert stream_cmd[0] == str(rc.STREAM_MTX_TO_OOC_BIN)
    assert stream_cmd[stream_cmd.index("--input") + 1] == str(bin_path)
    assert stream_cmd[stream_cmd.index("--input-format") + 1] == "bin"
    assert stream_cmd[stream_cmd.index("--format") + 1] == "egooc-varint"
    assert stream_cmd[stream_cmd.index("--disk-floor-gib") + 1] == "10.0"
    assert stream_cmd[stream_cmd.index("--output") + 1] == str(egooc_path)

    ooc_cmd = rc._build_metal_ooc_multilevel_cmd(
        egooc_path, coords_path, tel_path, disk_floor_gib=10.0
    )
    assert ooc_cmd[0] == str(rc.METAL_BENCH_BIN)
    assert ooc_cmd[ooc_cmd.index("--backend") + 1] == "metal"
    assert ooc_cmd[ooc_cmd.index("--residency") + 1] == "ooc"
    assert ooc_cmd[ooc_cmd.index("--method") + 1] == "multilevel"
    assert ooc_cmd[ooc_cmd.index("--repulsion-kernel") + 1] == "cauchy"
    assert ooc_cmd[ooc_cmd.index("--k2") + 1] == "32"
    assert ooc_cmd[ooc_cmd.index("--lr-divisor") + 1] == "2.0"
    assert ooc_cmd[ooc_cmd.index("--iters") + 1] == "120"
    assert ooc_cmd[ooc_cmd.index("--refine-rounds") + 1] == "2"
    assert ooc_cmd[ooc_cmd.index("--refine-fp-policy") + 1] == "density-capped"
    assert ooc_cmd[ooc_cmd.index("--refine-density-cap-mult") + 1] == "2.0"
    assert ooc_cmd[ooc_cmd.index("--ooc-refine-strategy") + 1] == "streaming-16bpn"
    assert ooc_cmd[ooc_cmd.index("--ooc-anchor-strategy") + 1] == "disk-stream"
    assert ooc_cmd[ooc_cmd.index("--disk-floor-gib") + 1] == "10.0"
    assert ooc_cmd[ooc_cmd.index("--graph-component-scope") + 1] == "lcc"
    assert ooc_cmd[ooc_cmd.index("--seed") + 1] == "42"
    assert "--skip-eval" in ooc_cmd
    assert ooc_cmd[ooc_cmd.index("--input") + 1] == str(egooc_path)
    assert ooc_cmd[ooc_cmd.index("--out-npy") + 1] == str(coords_path)
    assert ooc_cmd[ooc_cmd.index("--out-json") + 1] == str(tel_path)
    for forbidden in (
        "--bridge-reattach",
        "--coercive-1hop",
        "--spring-1hop",
        "--tether-deg-exp",
        "--dog-beta",
    ):
        assert forbidden not in ooc_cmd


def test_process_single_matrix_post_lcc_max_edges_gate(tmp_path: Path, monkeypatch) -> None:
    mtx_src = _write_toy_cycle_mtx(tmp_path / "src.mtx", n=15)

    def fake_download(entry: MatrixEntry, tmp_dir: Path) -> Path:
        dst = tmp_dir / f"{entry.slug}.mtx"
        dst.write_text(mtx_src.read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run must not be called when e_lcc > max_edges")

    monkeypatch.setattr(rc, "download_and_extract_mtx", fake_download)
    monkeypatch.setattr(rc.subprocess, "run", fail_if_called)
    monkeypatch.setattr(rc, "TMP_DIR", tmp_path / "tmp")
    monkeypatch.setattr(rc, "COORDS_DIR", tmp_path / "coords")
    monkeypatch.setattr(rc, "TELEMETRY_DIR", tmp_path / "telemetry")
    monkeypatch.setattr(rc, "FULL_WEBP_DIR", tmp_path / "full")
    monkeypatch.setattr(rc, "THUMB_WEBP_DIR", tmp_path / "thumbs")

    rec = rc._process_single_matrix(_make_entry(), render_backend="cpu", max_edges=10)
    assert not called
    assert rec["status"] == "skipped"
    assert rec["reason"] == "e_lcc=15 exceeds max_edges=10"
    assert rec["e_lcc"] == 15
    assert not list((tmp_path / "tmp").glob("*"))


def test_process_single_matrix_tier2_ooc_multilevel_flow_and_egooc_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    mtx_src = _write_toy_cycle_mtx(tmp_path / "src.mtx", n=12)

    def fake_download(entry: MatrixEntry, tmp_dir: Path) -> Path:
        dst = tmp_dir / f"{entry.slug}.mtx"
        dst.write_text(mtx_src.read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    invoked_cmds: list[list[str]] = []

    def fake_subproc(cmd: list[str], **kwargs):
        invoked_cmds.append(cmd)
        if cmd[0] == str(rc.STREAM_MTX_TO_OOC_BIN):
            out_egooc = Path(cmd[cmd.index("--output") + 1])
            out_egooc.write_bytes(b"FAKE_EGOOC")
        elif cmd[0] == str(rc.METAL_BENCH_BIN):
            assert Path(cmd[cmd.index("--input") + 1]).exists()
            out_npy = Path(cmd[cmd.index("--out-npy") + 1])
            out_json = Path(cmd[cmd.index("--out-json") + 1])
            np.save(out_npy, np.zeros((12, 2), dtype=np.float32))
            out_json.write_text(
                json.dumps(
                    {
                        "num_nodes": 12,
                        "num_edges": 12,
                        "opt_ms": 10.0,
                        "prep_ms": 2.0,
                        "total_ms": 15.0,
                        "peak_host_prep_bytes": 1024,
                        "metal_allocated_bytes": 2048,
                    }
                ),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_render(bin_path, coords_path, full_path, thumb_path, *, backend="gpu"):
        # .egooc must already have been unlinked before rendering starts
        assert not (tmp_path / "tmp" / "Synth__toy.egooc").exists()
        full_path.write_bytes(b"WEBP")
        thumb_path.write_bytes(b"WEBP")
        return {
            "u_canvas": 0.5,
            "dr_rho": 1.2,
            "clipped_outliers": 0,
            "active_pixels": 100,
            "rare_pixels": 0,
            "full_bytes": 4,
            "thumb_bytes": 4,
            "backend": backend,
        }

    monkeypatch.setattr(rc, "download_and_extract_mtx", fake_download)
    monkeypatch.setattr(rc.subprocess, "run", fake_subproc)
    monkeypatch.setattr(rc, "render_graph_webp_gpu", fake_render)
    monkeypatch.setattr(rc, "TMP_DIR", tmp_path / "tmp")
    monkeypatch.setattr(rc, "COORDS_DIR", tmp_path / "coords")
    monkeypatch.setattr(rc, "TELEMETRY_DIR", tmp_path / "telemetry")
    monkeypatch.setattr(rc, "FULL_WEBP_DIR", tmp_path / "full")
    monkeypatch.setattr(rc, "THUMB_WEBP_DIR", tmp_path / "thumbs")

    rec = rc._process_single_matrix(
        _make_entry(nrows=12, ncols=12, nnz=12),
        render_backend="gpu",
        incore_ram_limit_gib=1e-7,
        min_free_gib=10.0,
    )
    assert rec["status"] == "ok", rec.get("reason")
    assert rec["execution_tier"] == "multilevel-ooc"
    assert len(invoked_cmds) == 2
    assert invoked_cmds[0][0] == str(rc.STREAM_MTX_TO_OOC_BIN)
    assert invoked_cmds[1][0] == str(rc.METAL_BENCH_BIN)
    assert invoked_cmds[1][invoked_cmds[1].index("--method") + 1] == "multilevel"
    assert invoked_cmds[1][invoked_cmds[1].index("--ooc-anchor-strategy") + 1] == "disk-stream"
    assert not list((tmp_path / "tmp").glob("*"))


@pytest.mark.parametrize(
    ("gpu_max_nodes", "expected_backend"),
    [
        (10, "cpu"),
        (15, "gpu"),
        (None, "gpu"),
    ],
)
def test_process_single_matrix_gpu_max_nodes_routing(
    tmp_path: Path,
    monkeypatch,
    gpu_max_nodes: int | None,
    expected_backend: str,
) -> None:
    mtx_src = _write_toy_cycle_mtx(tmp_path / "src.mtx", n=15)

    def fake_download(entry: MatrixEntry, tmp_dir: Path) -> Path:
        dst = tmp_dir / f"{entry.slug}.mtx"
        dst.write_text(mtx_src.read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    def fake_subproc(cmd: list[str], **kwargs):
        out_npy = Path(cmd[cmd.index("--out-npy") + 1])
        out_json = Path(cmd[cmd.index("--out-json") + 1])
        np.save(out_npy, np.zeros((15, 2), dtype=np.float32))
        out_json.write_text(
            json.dumps(
                {
                    "num_nodes": 15,
                    "num_edges": 15,
                    "opt_ms": 5.0,
                    "prep_ms": 1.0,
                    "total_ms": 8.0,
                    "peak_host_prep_bytes": 512,
                    "metal_allocated_bytes": 1024,
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    observed_render_backends: list[str] = []

    def fake_render(bin_path, coords_path, full_path, thumb_path, *, backend="gpu"):
        observed_render_backends.append(backend)
        full_path.write_bytes(b"WEBP")
        thumb_path.write_bytes(b"WEBP")
        return {
            "u_canvas": 0.5,
            "dr_rho": 1.0,
            "clipped_outliers": 0,
            "active_pixels": 50,
            "rare_pixels": 0,
            "full_bytes": 4,
            "thumb_bytes": 4,
            # Omit "backend" here to also verify default fallback to effective_render_backend.
        }

    monkeypatch.setattr(rc, "download_and_extract_mtx", fake_download)
    monkeypatch.setattr(rc.subprocess, "run", fake_subproc)
    monkeypatch.setattr(rc, "render_graph_webp_gpu", fake_render)
    monkeypatch.setattr(rc, "TMP_DIR", tmp_path / "tmp")
    monkeypatch.setattr(rc, "COORDS_DIR", tmp_path / "coords")
    monkeypatch.setattr(rc, "TELEMETRY_DIR", tmp_path / "telemetry")
    monkeypatch.setattr(rc, "FULL_WEBP_DIR", tmp_path / "full")
    monkeypatch.setattr(rc, "THUMB_WEBP_DIR", tmp_path / "thumbs")

    rec = rc._process_single_matrix(
        _make_entry(nrows=15, ncols=15, nnz=15),
        render_backend="gpu",
        gpu_max_nodes=gpu_max_nodes,
    )
    assert rec["status"] == "ok", rec.get("reason")
    assert observed_render_backends == [expected_backend]
    assert rec["render_stats"]["backend"] == expected_backend


def test_parse_args_defaults_and_flags() -> None:
    defaults = rc.parse_args([])
    assert defaults.max_edges == 100_000_000
    assert defaults.incore_ram_limit_gib == 14.0
    assert defaults.bench_timeout_s == 3600
    assert defaults.min_free_gib == 10.0
    assert defaults.include_rectangular is True
    assert defaults.order == "default"
    assert defaults.gpu_max_nodes is None
    assert defaults.shard_index == 0
    assert defaults.shard_count == 1

    custom = rc.parse_args(
        [
            "--square-only",
            "--order",
            "asc-nnz",
            "--gpu-max-nodes",
            "30000000",
            "--shard-index",
            "1",
            "--shard-count",
            "4",
            "--max-edges",
            "50000000",
            "--incore-ram-limit-gib",
            "12.5",
            "--bench-timeout-s",
            "7200",
        ]
    )
    assert custom.include_rectangular is False
    assert custom.order == "asc-nnz"
    assert custom.gpu_max_nodes == 30_000_000
    assert custom.shard_index == 1
    assert custom.shard_count == 4
    assert custom.max_edges == 50_000_000
    assert custom.incore_ram_limit_gib == 12.5
    assert custom.bench_timeout_s == 7200


def test_main_checks_work_dir_disk_usage_order_sharding_and_resume_preservation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    work_dir = tmp_path / "work_custom"
    cache_csv = work_dir / "cache" / "ssstats.csv"
    manifest_path = work_dir / "manifest.jsonl"
    coords_dir = work_dir / "coords"
    tel_dir = work_dir / "telemetry"
    full_dir = tmp_path / "full"
    thumb_dir = tmp_path / "thumbs"

    for d in (cache_csv.parent, coords_dir, tel_dir, full_dir, thumb_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Dummy required executables
    for attr, fname in (
        ("METAL_BENCH_BIN", "metal_ooc_bench"),
        ("STREAM_MTX_TO_OOC_BIN", "stream_mtx_to_ooc"),
        ("EGRAPH_RENDER_BIN", "egraph_render"),
    ):
        bin_f = tmp_path / fname
        bin_f.write_text("#!/bin/sh\n", encoding="utf-8")
        monkeypatch.setattr(rc, attr, bin_f)

    # Populate cache CSV with 1 completed matrix + 2 pending matrices
    csv_rows = [
        "3",
        "31-Oct-2023 18:12:37",
        "Exist,m_done,1000,1000,1000000,1,0,0,1,1.0,1.0,structural problem,1000000",
        "Large,m_large,100,100,500,1,0,0,1,1.0,1.0,graph,500",
        "Small,m_small,10,20,50,1,0,0,0,0.0,0.0,bipartite,50",
    ]
    cache_csv.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")

    # Pre-populate valid artifacts & manifest record for Exist/m_done
    (full_dir / "Exist__m_done.webp").write_bytes(b"ok")
    (thumb_dir / "Exist__m_done.webp").write_bytes(b"ok")
    (coords_dir / "Exist__m_done.npy").write_bytes(b"ok")
    (tel_dir / "Exist__m_done.json").write_bytes(b"{}")
    manifest_path.write_text(
        json.dumps({"id": "Exist/m_done", "slug": "Exist__m_done", "status": "ok"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(rc, "WORK_DIR", work_dir)
    monkeypatch.setattr(rc, "CACHE_CSV_PATH", cache_csv)
    monkeypatch.setattr(rc, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(rc, "TMP_DIR", work_dir / "tmp")
    monkeypatch.setattr(rc, "COORDS_DIR", coords_dir)
    monkeypatch.setattr(rc, "TELEMETRY_DIR", tel_dir)
    monkeypatch.setattr(rc, "FULL_WEBP_DIR", full_dir)
    monkeypatch.setattr(rc, "THUMB_WEBP_DIR", thumb_dir)

    disk_paths_checked: list[Path] = []
    _DiskUsage = namedtuple("_DiskUsage", ("total", "used", "free"))

    def fake_disk_low(path):
        disk_paths_checked.append(Path(path))
        return _DiskUsage(100 * 1024**3, 95 * 1024**3, 5 * 1024**3)

    monkeypatch.setattr(rc.shutil, "disk_usage", fake_disk_low)
    code_low = rc.main(["--resume", "--min-free-gib", "10.0"])
    assert code_low == 2
    assert disk_paths_checked == [work_dir]

    # Now run with ample disk space and --resume --order asc-nnz
    processed_ids: list[str] = []

    def fake_process(entry: MatrixEntry, **kwargs):
        processed_ids.append(entry.id)
        return {
            "id": entry.id,
            "slug": entry.slug,
            "status": "ok",
            "v_lcc": 10,
            "e_lcc": 20,
            "execution_tier": "deg-tether-incore",
            "timings_s": {"total": 0.1},
        }

    monkeypatch.setattr(
        rc.shutil,
        "disk_usage",
        lambda path: _DiskUsage(100 * 1024**3, 10 * 1024**3, 90 * 1024**3),
    )
    monkeypatch.setattr(rc, "_process_single_matrix", fake_process)

    code_ok = rc.main(["--resume", "--order", "asc-nnz", "--min-free-gib", "10.0"])
    assert code_ok == 0
    # Exist/m_done preserved; Small/m_small (nnz=50) precedes Large/m_large (nnz=500)
    assert processed_ids == ["Small/m_small", "Large/m_large"]

    # Verify sharding partitions pending work cleanly across both shards
    processed_ids.clear()
    code_shard0 = rc.main(
        ["--resume", "--order", "asc-nnz", "--shard-index", "0", "--shard-count", "2"]
    )
    assert code_shard0 == 0
    assert processed_ids == ["Small/m_small"]

    processed_ids.clear()
    code_shard1 = rc.main(
        ["--resume", "--order", "asc-nnz", "--shard-index", "1", "--shard-count", "2"]
    )
    assert code_shard1 == 0
    assert processed_ids == ["Large/m_large"]
