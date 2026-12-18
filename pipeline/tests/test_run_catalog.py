"""Unit tests for pipeline.run_catalog command construction and CLI guards."""

from __future__ import annotations

from pathlib import Path

import pipeline.run_catalog as rc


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
