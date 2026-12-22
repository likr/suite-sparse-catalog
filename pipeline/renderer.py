"""3-layer asinh/mid-rank CDF perceptual graph renderer (Rust GPU default + Numba reference) + WebP export."""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numba
import numpy as np
from PIL import Image

EGRAPH_RENDER_BIN = Path(
    os.environ.get(
        "EGRAPH_RENDER_BIN",
        str(Path.home() / "egraph-next" / "target" / "release" / "egraph_render"),
    )
)

_LAB_EPS = 216.0 / 24389.0  # (6 / 29)^3
_LAB_KAPPA = 24389.0 / 27.0  # (29 / 3)^3
_LAB_DELTA = 6.0 / 29.0
_D65_XN = 0.95047
_D65_YN = 1.00000
_D65_ZN = 1.08883
_POW25_7 = 6103515625.0  # 25^7


def _hex_to_rgb_u8(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


@numba.njit(cache=True, fastmath=False)
def _srgb_unit_to_linear_scalar(c: float) -> float:
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


@numba.njit(cache=True, fastmath=False)
def _linear_to_srgb_unit_scalar(c: float) -> float:
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


@numba.njit(cache=True, fastmath=False)
def _lab_f_scalar(t: float) -> float:
    if t > _LAB_EPS:
        return t ** (1.0 / 3.0)
    return (_LAB_KAPPA * t + 16.0) / 116.0


@numba.njit(cache=True, fastmath=False)
def _lab_finv_scalar(t: float) -> float:
    if t > _LAB_DELTA:
        return t * t * t
    return 3.0 * (_LAB_DELTA * _LAB_DELTA) * (t - 4.0 / 29.0)


@numba.njit(cache=True, fastmath=False)
def _linear_rgb_to_lab_scalar(r: float, g: float, b: float) -> tuple[float, float, float]:
    """IEC 61966-2-1 linear sRGB -> CIE L*a*b* (D65 2-degree observer)."""
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _D65_XN
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / _D65_YN
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _D65_ZN
    fx = _lab_f_scalar(x)
    fy = _lab_f_scalar(y)
    fz = _lab_f_scalar(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return l_star, a_star, b_star


@numba.njit(cache=True, fastmath=False)
def _lab_to_linear_rgb_raw_scalar(
    l_star: float, a_star: float, b_star: float
) -> tuple[float, float, float]:
    fy = (l_star + 16.0) / 116.0
    fx = fy + a_star / 500.0
    fz = fy - b_star / 200.0
    x = _D65_XN * _lab_finv_scalar(fx)
    y = _D65_YN * _lab_finv_scalar(fy)
    z = _D65_ZN * _lab_finv_scalar(fz)
    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return r, g, b


@numba.njit(cache=True, fastmath=False)
def _lab_to_linear_rgb_gamut_clip(
    l_star: float, a_star: float, b_star: float
) -> tuple[float, float, float]:
    """Convert CIE L*a*b* to in-gamut linear sRGB [0, 1]^3 preserving L* and hue via chroma bisection."""
    l_clamped = min(max(l_star, 0.0), 100.0)
    r, g, b = _lab_to_linear_rgb_raw_scalar(l_clamped, a_star, b_star)
    if 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0:
        return r, g, b

    lo = 0.0
    hi = 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        rm, gm, bm = _lab_to_linear_rgb_raw_scalar(l_clamped, a_star * mid, b_star * mid)
        if 0.0 <= rm <= 1.0 and 0.0 <= gm <= 1.0 and 0.0 <= bm <= 1.0:
            lo = mid
        else:
            hi = mid
    r_ok, g_ok, b_ok = _lab_to_linear_rgb_raw_scalar(l_clamped, a_star * lo, b_star * lo)
    return (
        min(max(r_ok, 0.0), 1.0),
        min(max(g_ok, 0.0), 1.0),
        min(max(b_ok, 0.0), 1.0),
    )


@numba.njit(cache=True, fastmath=False)
def _srgb_u8_to_lab_scalar(r_u8: int, g_u8: int, b_u8: int) -> tuple[float, float, float]:
    r_lin = _srgb_unit_to_linear_scalar(float(r_u8) / 255.0)
    g_lin = _srgb_unit_to_linear_scalar(float(g_u8) / 255.0)
    b_lin = _srgb_unit_to_linear_scalar(float(b_u8) / 255.0)
    return _linear_rgb_to_lab_scalar(r_lin, g_lin, b_lin)


@numba.njit(cache=True, fastmath=False)
def _ciede2000_scalar(
    l1: float,
    a1: float,
    b1: float,
    l2: float,
    a2: float,
    b2: float,
) -> float:
    """Exact Sharma, Wu, Dalal (2005) CIEDE2000 perceptual color difference (kL=kC=kH=1)."""
    c1 = math.sqrt(a1 * a1 + b1 * b1)
    c2 = math.sqrt(a2 * a2 + b2 * b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar ** 7
    g_fac = 0.5 * (1.0 - math.sqrt(c_bar7 / (c_bar7 + _POW25_7)))

    ap1 = (1.0 + g_fac) * a1
    ap2 = (1.0 + g_fac) * a2
    cp1 = math.sqrt(ap1 * ap1 + b1 * b1)
    cp2 = math.sqrt(ap2 * ap2 + b2 * b2)

    rad2deg = 180.0 / math.pi
    deg2rad = math.pi / 180.0

    if cp1 <= 1e-12:
        hp1 = 0.0
    else:
        hp1 = math.atan2(b1, ap1) * rad2deg
        if hp1 < 0.0:
            hp1 += 360.0

    if cp2 <= 1e-12:
        hp2 = 0.0
    else:
        hp2 = math.atan2(b2, ap2) * rad2deg
        if hp2 < 0.0:
            hp2 += 360.0

    d_lp = l2 - l1
    d_cp = cp2 - cp1

    cp_prod = cp1 * cp2
    if cp_prod <= 1e-24:
        d_hp = 0.0
    else:
        diff_h = hp2 - hp1
        if abs(diff_h) <= 180.0:
            d_hp = diff_h
        elif diff_h > 180.0:
            d_hp = diff_h - 360.0
        else:
            d_hp = diff_h + 360.0

    d_big_hp = 2.0 * math.sqrt(cp_prod) * math.sin(0.5 * d_hp * deg2rad)

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (cp1 + cp2)

    if cp_prod <= 1e-24:
        h_bar_p = hp1 + hp2
    else:
        sum_h = hp1 + hp2
        if abs(hp1 - hp2) <= 180.0:
            h_bar_p = 0.5 * sum_h
        elif sum_h < 360.0:
            h_bar_p = 0.5 * (sum_h + 360.0)
        else:
            h_bar_p = 0.5 * (sum_h - 360.0)

    t_val = (
        1.0
        - 0.17 * math.cos((h_bar_p - 30.0) * deg2rad)
        + 0.24 * math.cos((2.0 * h_bar_p) * deg2rad)
        + 0.32 * math.cos((3.0 * h_bar_p + 6.0) * deg2rad)
        - 0.20 * math.cos((4.0 * h_bar_p - 63.0) * deg2rad)
    )
    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p ** 7
    r_c = 2.0 * math.sqrt(c_bar_p7 / (c_bar_p7 + _POW25_7))

    lm50_sq = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * lm50_sq) / math.sqrt(20.0 + lm50_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t_val
    r_t = -math.sin(2.0 * d_theta * deg2rad) * r_c

    t_l = d_lp / s_l
    t_c = d_cp / s_c
    t_h = d_big_hp / s_h
    val_sq = t_l * t_l + t_c * t_c + t_h * t_h + r_t * t_c * t_h
    return math.sqrt(max(val_sq, 0.0))


@numba.njit(cache=True, fastmath=False)
def _lab_to_srgb_u8_scalar(l_star: float, a_star: float, b_star: float) -> tuple[int, int, int]:
    r_lin, g_lin, b_lin = _lab_to_linear_rgb_gamut_clip(l_star, a_star, b_star)
    sr = _linear_to_srgb_unit_scalar(r_lin)
    sg = _linear_to_srgb_unit_scalar(g_lin)
    sb = _linear_to_srgb_unit_scalar(b_lin)
    ru = min(max(int(math.floor(sr * 255.0 + 0.5)), 0), 255)
    gu = min(max(int(math.floor(sg * 255.0 + 0.5)), 0), 255)
    bu = min(max(int(math.floor(sb * 255.0 + 0.5)), 0), 255)
    return ru, gu, bu


@dataclass(frozen=True)
class ToneMapCalibration:
    """Global zoom-consistent asinh + mid-rank CDF tone-mapping calibration."""

    beta: float
    c0: float
    c_max: float
    sorted_knots: np.ndarray
    n_active: int


def calibrate_asinh_midrank_cdf(
    field: np.ndarray,
    *,
    beta: float = 0.4,
    c0: float = 10.0,
    eps: float = 1e-6,
    max_knots: int = 262_144,
) -> ToneMapCalibration:
    """
    Calibrate global tone-map parameters (c0, c_max, sorted non-zero knots)
    for u(c) = (1 - beta) * asinh(c / c0) / asinh(c_max / c0) + beta * CDF_nz^mid(c).
    """
    arr = np.asarray(field, dtype=np.float32)
    active = arr[arr > float(eps)]
    n_active = int(active.size)
    if n_active == 0:
        return ToneMapCalibration(
            beta=float(beta),
            c0=float(c0),
            c_max=0.0,
            sorted_knots=np.empty(0, dtype=np.float32),
            n_active=0,
        )

    c_max = float(np.max(active))
    cap = max(int(max_knots), 1)
    if n_active > cap:
        idx = (np.arange(cap, dtype=np.int64) * n_active + (n_active // 2)) // cap
        sub = active[np.minimum(idx, n_active - 1)]
        knots = np.sort(sub.astype(np.float32, copy=True))
        if knots[-1] < np.float32(c_max):
            knots[-1] = np.float32(c_max)
    else:
        knots = np.sort(active.astype(np.float32, copy=True))

    return ToneMapCalibration(
        beta=float(beta),
        c0=float(c0),
        c_max=c_max,
        sorted_knots=knots,
        n_active=n_active,
    )


def apply_asinh_midrank_cdf(
    field: np.ndarray,
    calib: ToneMapCalibration,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply a calibrated asinh + mid-rank CDF curve to a density field in [0.0, 1.0]."""
    arr = np.asarray(field, dtype=np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    if calib.n_active <= 0 or calib.c_max <= 0.0 or calib.sorted_knots.size == 0:
        return out

    mask = arr > float(eps)
    if not np.any(mask):
        return out

    vals = arr[mask]
    c0 = max(float(calib.c0), 1e-9)
    denom = math.asinh(max(float(calib.c_max), float(eps)) / c0)
    if denom <= 1e-12:
        asinh_term = np.ones_like(vals, dtype=np.float64)
    else:
        asinh_term = np.arcsinh(vals.astype(np.float64) / c0) / denom
        asinh_term = np.clip(asinh_term, 0.0, 1.0)

    knots = calib.sorted_knots
    m_knots = float(knots.size)
    left = np.searchsorted(knots, vals, side="left")
    right = np.searchsorted(knots, vals, side="right")
    cdf_mid = (0.5 * (left + right)) / m_knots

    beta = float(np.clip(calib.beta, 0.0, 1.0))
    u_vals = (1.0 - beta) * asinh_term + beta * cdf_mid
    out[mask] = np.clip(u_vals, 0.0, 1.0).astype(np.float32)
    return out


def compute_viewport_transform_f64(
    coords_f64: np.ndarray,
    width: int,
    height: int,
    *,
    pad_frac: float = 0.04,
    quantile: float = 0.998,
    zoom: float = 1.0,
    center_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute equal-aspect float64 viewport mapping parameters."""
    pts = np.asarray(coords_f64, dtype=np.float64)
    w = int(width)
    h = int(height)
    cx_box = 0.5 * float(w)
    cy_box = 0.5 * float(h)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        return {
            "cx_data": 0.0,
            "cy_data": 0.0,
            "scale": 1.0,
            "base_scale": 1.0,
            "cx_box": cx_box,
            "cy_box": cy_box,
            "zoom": float(zoom),
            "bounds": (0.0, 0.0, 0.0, 0.0),
            "width": w,
            "height": h,
            "n_nonfinite": 0 if pts.size == 0 else int(pts.shape[0]),
            "clipped_outliers": 0,
        }

    finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    if not np.any(finite):
        return {
            "cx_data": 0.0,
            "cy_data": 0.0,
            "scale": 1.0,
            "base_scale": 1.0,
            "cx_box": cx_box,
            "cy_box": cy_box,
            "zoom": float(zoom),
            "bounds": (0.0, 0.0, 0.0, 0.0),
            "width": w,
            "height": h,
            "n_nonfinite": int(pts.shape[0]),
            "clipped_outliers": 0,
        }

    valid = pts[finite]
    q = float(np.clip(quantile, 0.5, 1.0))
    if q < 1.0:
        tail = 0.5 * (1.0 - q)
        xmin, xmax = np.quantile(valid[:, 0], [tail, 1.0 - tail])
        ymin, ymax = np.quantile(valid[:, 1], [tail, 1.0 - tail])
    else:
        xmin, ymin = np.min(valid, axis=0)
        xmax, ymax = np.max(valid, axis=0)

    xspan = max(float(xmax - xmin), 1e-12)
    yspan = max(float(ymax - ymin), 1e-12)
    avail_w = max(float(w) * (1.0 - 2.0 * float(pad_frac)), 1.0)
    avail_h = max(float(h) * (1.0 - 2.0 * float(pad_frac)), 1.0)
    base_scale = min(avail_w / xspan, avail_h / yspan)
    z = max(float(zoom), 1e-12)
    scale = base_scale * z

    if center_xy is not None:
        cx_data = float(center_xy[0])
        cy_data = float(center_xy[1])
    else:
        cx_data = 0.5 * float(xmin + xmax)
        cy_data = 0.5 * float(ymin + ymax)

    outliers = int(
        np.sum(
            finite
            & (
                (pts[:, 0] < xmin)
                | (pts[:, 0] > xmax)
                | (pts[:, 1] < ymin)
                | (pts[:, 1] > ymax)
            )
        )
    )
    return {
        "cx_data": float(cx_data),
        "cy_data": float(cy_data),
        "scale": float(scale),
        "base_scale": float(base_scale),
        "cx_box": float(cx_box),
        "cy_box": float(cy_box),
        "zoom": float(z),
        "bounds": (float(xmin), float(xmax), float(ymin), float(ymax)),
        "width": w,
        "height": h,
        "n_nonfinite": int(np.sum(~finite)),
        "clipped_outliers": outliers,
    }


def _iter_edge_chunks(edges: np.ndarray, *, chunk_size: int = 1_000_000) -> Iterator[np.ndarray]:
    arr_in = np.asarray(edges)
    if arr_in.ndim != 2 or arr_in.shape[1] < 2:
        raise ValueError(f"Expected (M, >=2) edges array, got {arr_in.shape}")
    step = max(int(chunk_size), 1)
    total_rows = int(arr_in.shape[0])
    for start in range(0, total_rows, step):
        end = min(start + step, total_rows)
        sl = arr_in[start:end, :2]
        if sl.dtype != np.uint32 or not sl.flags["C_CONTIGUOUS"]:
            sl = np.ascontiguousarray(sl, dtype=np.uint32)
        yield sl


@numba.njit(cache=True)
def _compute_degrees_from_chunk(deg: np.ndarray, edge_chunk: np.ndarray, n_nodes: int) -> None:
    m = edge_chunk.shape[0]
    for e in range(m):
        u = int(edge_chunk[e, 0])
        v = int(edge_chunk[e, 1])
        if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v:
            deg[u] += 1
            deg[v] += 1


@numba.njit(cache=True)
def _fill_csr_from_chunk(
    indices: np.ndarray,
    cursor: np.ndarray,
    edge_chunk: np.ndarray,
    n_nodes: int,
) -> None:
    m = edge_chunk.shape[0]
    for e in range(m):
        u = int(edge_chunk[e, 0])
        v = int(edge_chunk[e, 1])
        if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v:
            pu = int(cursor[u])
            indices[pu] = np.uint32(v)
            cursor[u] = np.uint32(pu + 1)
            pv = int(cursor[v])
            indices[pv] = np.uint32(u)
            cursor[v] = np.uint32(pv + 1)


@numba.njit(cache=True)
def _analyze_rare_structures_numba(
    n_nodes: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    coords_f64: np.ndarray,
    has_coords: bool,
    bbox_diag: float,
    max_small_comp: int,
    max_bridge_subcomp: int,
    min_chain_len: int,
    top_k_rare: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    O(N + M) iterative Tarjan bridge / bridge-isolated subcomponent / small-component /
    peripheral degree<=2 chain analyzer selecting top-K rare structures.
    """
    rare_node_mask = np.zeros(n_nodes, dtype=np.uint8)
    rare_bridge_child = np.zeros(n_nodes, dtype=np.uint8)
    parent = np.full(n_nodes, -1, dtype=np.int32)
    stats_vec = np.zeros(7, dtype=np.int64)
    if n_nodes == 0 or top_k_rare <= 0:
        return rare_node_mask, rare_bridge_child, parent, stats_vec

    deg = np.empty(n_nodes, dtype=np.int32)
    for i in range(n_nodes):
        deg[i] = int(indptr[i + 1]) - int(indptr[i])

    comp_id = np.full(n_nodes, -1, dtype=np.int32)
    bfs_q = np.empty(n_nodes, dtype=np.int32)
    comp_sizes_list = np.empty(n_nodes, dtype=np.int32)
    comp_roots = np.empty(n_nodes, dtype=np.int32)
    n_comps = 0
    main_comp_size = 0

    for s in range(n_nodes):
        if comp_id[s] != -1:
            continue
        cid = n_comps
        n_comps += 1
        head = 0
        tail = 0
        bfs_q[tail] = s
        tail += 1
        comp_id[s] = cid
        best_root = s
        best_deg = deg[s]
        while head < tail:
            u = int(bfs_q[head])
            head += 1
            if deg[u] > best_deg:
                best_deg = deg[u]
                best_root = u
            for p in range(int(indptr[u]), int(indptr[u + 1])):
                v = int(indices[p])
                if comp_id[v] == -1:
                    comp_id[v] = cid
                    bfs_q[tail] = v
                    tail += 1
        comp_sizes_list[cid] = tail
        comp_roots[cid] = best_root
        if tail > main_comp_size:
            main_comp_size = tail

    disc = np.full(n_nodes, -1, dtype=np.int32)
    low = np.zeros(n_nodes, dtype=np.int32)
    sub_size = np.ones(n_nodes, dtype=np.int32)
    euler_node = np.empty(n_nodes, dtype=np.int32)
    stk_u = np.empty(n_nodes, dtype=np.int32)
    stk_e = np.empty(n_nodes, dtype=np.int32)
    multi_parent = np.zeros(n_nodes, dtype=np.uint8)
    is_bridge_child = np.zeros(n_nodes, dtype=np.uint8)

    timer = 0
    n_bridges = 0
    for cid in range(n_comps):
        root = int(comp_roots[cid])
        if disc[root] != -1:
            continue
        sp = 0
        stk_u[0] = root
        stk_e[0] = int(indptr[root])
        disc[root] = timer
        low[root] = timer
        euler_node[timer] = root
        timer += 1
        while sp >= 0:
            u = int(stk_u[sp])
            p = int(stk_e[sp])
            end_u = int(indptr[u + 1])
            if p < end_u:
                stk_e[sp] = p + 1
                v = int(indices[p])
                if disc[v] == -1:
                    parent[v] = u
                    disc[v] = timer
                    low[v] = timer
                    euler_node[timer] = v
                    timer += 1
                    sp += 1
                    stk_u[sp] = v
                    stk_e[sp] = int(indptr[v])
                elif v == parent[u]:
                    if multi_parent[u] == 0:
                        multi_parent[u] = 1
                    else:
                        if disc[v] < low[u]:
                            low[u] = disc[v]
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                sp -= 1
                pu = int(parent[u])
                if pu != -1:
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                    sub_size[pu] += sub_size[u]
                    if low[u] > disc[pu]:
                        is_bridge_child[u] = 1
                        n_bridges += 1

    n_small_comps = 0
    for cid in range(n_comps):
        csz = int(comp_sizes_list[cid])
        if n_comps > 1 and csz < main_comp_size and 2 <= csz <= max_small_comp:
            n_small_comps += 1

    chain_vis = np.zeros(n_nodes, dtype=np.uint8)
    n_long_chains = 0
    for s in range(n_nodes):
        if deg[s] <= 2 and chain_vis[s] == 0:
            head = 0
            tail = 0
            bfs_q[tail] = s
            tail += 1
            chain_vis[s] = 1
            while head < tail:
                u = int(bfs_q[head])
                head += 1
                for p in range(int(indptr[u]), int(indptr[u + 1])):
                    v = int(indices[p])
                    if deg[v] <= 2 and chain_vis[v] == 0:
                        chain_vis[v] = 1
                        bfs_q[tail] = v
                        tail += 1
            if tail >= min_chain_len:
                n_long_chains += 1

    max_cands = n_small_comps + n_long_chains + 2 * n_bridges + 1
    cand_kind = np.empty(max_cands, dtype=np.int8)
    cand_id = np.empty(max_cands, dtype=np.int32)
    cand_edges = np.empty(max_cands, dtype=np.int32)
    cand_score = np.empty(max_cands, dtype=np.float64)
    n_cands = 0

    if n_small_comps > 0:
        for cid in range(n_comps):
            csz = int(comp_sizes_list[cid])
            if n_comps > 1 and csz < main_comp_size and 2 <= csz <= max_small_comp:
                root = int(comp_roots[cid])
                d_sum = 0
                d0 = disc[root]
                for k in range(csz):
                    d_sum += deg[int(euler_node[d0 + k])]
                cand_kind[n_cands] = 1
                cand_id[n_cands] = root
                cand_edges[n_cands] = max(d_sum // 2, 1)
                cand_score[n_cands] = 1000.0 + 100.0 / float(csz)
                n_cands += 1

    chain_seed = np.empty(max(n_long_chains, 1), dtype=np.int32)
    chain_len_arr = np.empty(max(n_long_chains, 1), dtype=np.int32)
    if n_long_chains > 0:
        chain_vis[:] = 0
        c_idx = 0
        for s in range(n_nodes):
            if deg[s] <= 2 and chain_vis[s] == 0:
                head = 0
                tail = 0
                bfs_q[tail] = s
                tail += 1
                chain_vis[s] = 1
                while head < tail:
                    u = int(bfs_q[head])
                    head += 1
                    for p in range(int(indptr[u]), int(indptr[u + 1])):
                        v = int(indices[p])
                        if deg[v] <= 2 and chain_vis[v] == 0:
                            chain_vis[v] = 1
                            bfs_q[tail] = v
                            tail += 1
                if tail >= min_chain_len:
                    chain_seed[c_idx] = s
                    chain_len_arr[c_idx] = tail
                    cand_kind[n_cands] = 3
                    cand_id[n_cands] = c_idx
                    cand_edges[n_cands] = max(tail - 1, 1)
                    cand_score[n_cands] = 520.0 + 4.0 * float(tail)
                    n_cands += 1
                    c_idx += 1

    n_dense_sub = 0
    ref_span = max(bbox_diag * 0.25, 1e-12)
    for v in range(n_nodes):
        if is_bridge_child[v] == 0:
            continue
        u = int(parent[v])
        sv = int(sub_size[v])
        csz = int(comp_sizes_list[int(comp_id[v])])
        sub_small = sv if sv <= csz - sv else (csz - sv)

        if 2 <= sub_small <= max_bridge_subcomp:
            d_sum = 0
            if sv <= csz - sv:
                d0 = int(disc[v])
                for k in range(sv):
                    d_sum += deg[int(euler_node[d0 + k])]
            else:
                comp_d0 = int(disc[int(comp_roots[int(comp_id[v])])])
                dv = int(disc[v])
                for k in range(comp_d0, dv):
                    d_sum += deg[int(euler_node[k])]
                for k in range(dv + sv, comp_d0 + csz):
                    d_sum += deg[int(euler_node[k])]
            int_edges = (d_sum - 1) // 2
            if int_edges > sub_small:
                n_dense_sub += 1
                max_poss = 0.5 * float(sub_small) * float(sub_small - 1)
                dens = float(int_edges) / max_poss if max_poss > 0.0 else 0.0
                if dens > 1.0:
                    dens = 1.0
                sv_cap = float(sub_small if sub_small < 30 else 30)
                cand_kind[n_cands] = 2
                cand_id[n_cands] = v
                cand_edges[n_cands] = int_edges + 1
                cand_score[n_cands] = 300.0 + 200.0 * (dens * dens * dens) + 5.0 * sv_cap
                n_cands += 1

        span_bonus = 0.0
        if has_coords and bbox_diag > 1e-12:
            dx = float(coords_f64[u, 0]) - float(coords_f64[v, 0])
            dy = float(coords_f64[u, 1]) - float(coords_f64[v, 1])
            if math.isfinite(dx) and math.isfinite(dy):
                elen = math.hypot(dx, dy)
                ratio = elen / ref_span
                if ratio > 4.0:
                    ratio = 4.0
                span_bonus = 100.0 * ratio
        else:
            min_d = deg[u] if deg[u] < deg[v] else deg[v]
            span_bonus = 10.0 / (1.0 + math.log1p(float(min_d)))

        sub_term = 1.5 * float(sub_small if sub_small < 20 else 20)
        cand_kind[n_cands] = 4
        cand_id[n_cands] = v
        cand_edges[n_cands] = 1
        cand_score[n_cands] = 10.0 + sub_term + span_bonus
        n_cands += 1

    order = np.argsort(-cand_score[:n_cands])
    used_edges = 0
    non_bridge_edges = 0
    bridge_reserve = min(32, max(top_k_rare // 32, 4)) if (n_bridges > 0 and top_k_rare >= 20) else 0
    non_bridge_cap = top_k_rare - bridge_reserve
    bridge_cap = max(bridge_reserve, 4) if top_k_rare >= 20 else top_k_rare
    single_group_cap = max(top_k_rare // 3, 250) if top_k_rare >= 500 else top_k_rare
    sel_nodes = 0
    sel_bridges = 0
    sel_kind4_bridges = 0
    chain_vis[:] = 0

    for idx_pos in range(n_cands):
        ci = int(order[idx_pos])
        kind = int(cand_kind[ci])
        ce = int(cand_edges[ci])
        if ce > single_group_cap and top_k_rare >= 500:
            continue
        if kind != 4 and non_bridge_edges + ce > non_bridge_cap and top_k_rare >= 20:
            continue
        if kind == 4 and sel_kind4_bridges >= bridge_cap and used_edges > 0:
            continue
        if used_edges > 0 and used_edges + ce > top_k_rare:
            if ce > 1:
                continue
            break
        cid_val = int(cand_id[ci])

        if kind == 1:
            d0 = int(disc[cid_val])
            csz = int(comp_sizes_list[int(comp_id[cid_val])])
            for k in range(csz):
                wn = int(euler_node[d0 + k])
                if rare_node_mask[wn] == 0:
                    rare_node_mask[wn] = 1
                    sel_nodes += 1
            used_edges += ce
            non_bridge_edges += ce
        elif kind == 2:
            sv = int(sub_size[cid_val])
            cid_comp = int(comp_id[cid_val])
            csz = int(comp_sizes_list[cid_comp])
            if sv <= csz - sv:
                d0 = int(disc[cid_val])
                for k in range(sv):
                    wn = int(euler_node[d0 + k])
                    if rare_node_mask[wn] == 0:
                        rare_node_mask[wn] = 1
                        sel_nodes += 1
            else:
                comp_d0 = int(disc[int(comp_roots[cid_comp])])
                dv = int(disc[cid_val])
                for k in range(comp_d0, dv):
                    wn = int(euler_node[k])
                    if rare_node_mask[wn] == 0:
                        rare_node_mask[wn] = 1
                        sel_nodes += 1
                for k in range(dv + sv, comp_d0 + csz):
                    wn = int(euler_node[k])
                    if rare_node_mask[wn] == 0:
                        rare_node_mask[wn] = 1
                        sel_nodes += 1
            if rare_bridge_child[cid_val] == 0:
                rare_bridge_child[cid_val] = 1
                sel_bridges += 1
            used_edges += ce
            non_bridge_edges += ce
        elif kind == 3:
            seed_u = int(chain_seed[cid_val])
            head = 0
            tail = 0
            bfs_q[tail] = seed_u
            tail += 1
            chain_vis[seed_u] = 1
            while head < tail:
                u = int(bfs_q[head])
                head += 1
                if rare_node_mask[u] == 0:
                    rare_node_mask[u] = 1
                    sel_nodes += 1
                for p in range(int(indptr[u]), int(indptr[u + 1])):
                    vn = int(indices[p])
                    if deg[vn] <= 2 and chain_vis[vn] == 0:
                        chain_vis[vn] = 1
                        bfs_q[tail] = vn
                        tail += 1
                    elif deg[vn] > 2 and is_bridge_child[u] != 0 and parent[u] == vn:
                        if rare_bridge_child[u] == 0:
                            rare_bridge_child[u] = 1
                            sel_bridges += 1
            used_edges += ce
            non_bridge_edges += ce
        elif kind == 4:
            pu = int(parent[cid_val])
            already_rare = (
                rare_node_mask[cid_val] != 0
                and pu != -1
                and rare_node_mask[pu] != 0
            )
            if not already_rare and rare_bridge_child[cid_val] == 0:
                rare_bridge_child[cid_val] = 1
                sel_bridges += 1
                sel_kind4_bridges += 1
                used_edges += 1
        if used_edges >= top_k_rare:
            break

    stats_vec[0] = n_bridges
    stats_vec[1] = n_small_comps
    stats_vec[2] = n_dense_sub
    stats_vec[3] = n_long_chains
    stats_vec[4] = sel_nodes
    stats_vec[5] = sel_bridges
    stats_vec[6] = used_edges
    return rare_node_mask, rare_bridge_child, parent, stats_vec


def extract_rare_structure_masks(
    n_nodes: int,
    edges: np.ndarray,
    *,
    coords_f64: np.ndarray | None = None,
    top_k_rare: int = 2000,
    max_small_comp: int = 64,
    max_bridge_subcomp: int = 100,
    min_chain_len: int = 8,
    chunk_size: int = 1_000_000,
) -> dict[str, Any]:
    """
    Detect top-K rare structural features via chunked CSR construction and
    iterative Tarjan DFS, freeing CSR buffers immediately afterward.
    """
    n = int(n_nodes)
    if n <= 0 or top_k_rare <= 0:
        return {
            "rare_node_mask": np.zeros(max(n, 0), dtype=np.uint8),
            "rare_bridge_child_mask": np.zeros(max(n, 0), dtype=np.uint8),
            "parent": np.full(max(n, 0), -1, dtype=np.int32),
            "stats": {
                "n_bridges": 0,
                "n_small_comps": 0,
                "n_dense_bridge_subcomps": 0,
                "n_long_chains": 0,
                "n_selected_rare_nodes": 0,
                "n_selected_rare_bridges": 0,
                "n_selected_rare_edges": 0,
            },
        }

    deg = np.zeros(n, dtype=np.uint32)
    for chunk in _iter_edge_chunks(edges, chunk_size=chunk_size):
        _compute_degrees_from_chunk(deg, chunk, n)

    indptr = np.empty(n + 1, dtype=np.uint32)
    indptr[0] = np.uint32(0)
    np.cumsum(deg, dtype=np.uint32, out=indptr[1:])
    total_nnz = int(indptr[n])
    del deg

    indices = np.empty(total_nnz, dtype=np.uint32)
    cursor = indptr[:-1].copy()
    for chunk in _iter_edge_chunks(edges, chunk_size=chunk_size):
        _fill_csr_from_chunk(indices, cursor, chunk, n)
    del cursor
    gc.collect()

    has_coords = coords_f64 is not None and coords_f64.shape[0] == n
    if has_coords:
        pts = np.asarray(coords_f64, dtype=np.float64)
        finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
        if np.any(finite):
            v = pts[finite]
            bbox_diag = float(
                math.hypot(
                    float(np.max(v[:, 0]) - np.min(v[:, 0])),
                    float(np.max(v[:, 1]) - np.min(v[:, 1])),
                )
            )
        else:
            bbox_diag = 0.0
    else:
        pts = np.empty((0, 2), dtype=np.float64)
        bbox_diag = 0.0

    rare_node_mask, rare_bridge_child, parent, stats_vec = _analyze_rare_structures_numba(
        n,
        indptr,
        indices,
        pts,
        bool(has_coords),
        float(bbox_diag),
        int(max_small_comp),
        int(max_bridge_subcomp),
        int(min_chain_len),
        int(top_k_rare),
    )

    del indptr, indices
    gc.collect()

    return {
        "rare_node_mask": rare_node_mask,
        "rare_bridge_child_mask": rare_bridge_child,
        "parent": parent,
        "stats": {
            "n_bridges": int(stats_vec[0]),
            "n_small_comps": int(stats_vec[1]),
            "n_dense_bridge_subcomps": int(stats_vec[2]),
            "n_long_chains": int(stats_vec[3]),
            "n_selected_rare_nodes": int(stats_vec[4]),
            "n_selected_rare_bridges": int(stats_vec[5]),
            "n_selected_rare_edges": int(stats_vec[6]),
        },
    }


@numba.njit(cache=True, fastmath=False)
def _accum_3layer_pixel(
    rho_e: np.ndarray,
    c2_re: np.ndarray,
    c2_im: np.ndarray,
    c4_re: np.ndarray,
    c4_im: np.ndarray,
    rho_rare: np.ndarray,
    px_i: int,
    py_i: int,
    w: int,
    h: int,
    cov: float,
    cos2: float,
    sin2: float,
    cos4: float,
    sin4: float,
    is_rare: bool,
) -> None:
    if 0 <= px_i < w and 0 <= py_i < h and cov > 0.0:
        c_f32 = np.float32(cov)
        rho_e[py_i, px_i] += c_f32
        c2_re[py_i, px_i] += np.float32(cov * cos2)
        c2_im[py_i, px_i] += np.float32(cov * sin2)
        c4_re[py_i, px_i] += np.float32(cov * cos4)
        c4_im[py_i, px_i] += np.float32(cov * sin4)
        if is_rare:
            rho_rare[py_i, px_i] += c_f32


@numba.njit(cache=True, fastmath=False)
def _wu_line_3layer_f64(
    rho_e: np.ndarray,
    c2_re: np.ndarray,
    c2_im: np.ndarray,
    c4_re: np.ndarray,
    c4_im: np.ndarray,
    rho_rare: np.ndarray,
    w: int,
    h: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    weight: float,
    is_rare: bool,
) -> None:
    """
    Xiaolin Wu AA straight-edge rasterizer accumulating rho_E, 4th-order cross-field (c2, c4),
    and structural rarity coverage rho_rare in float32 using float64 Liang-Barsky clipping.
    """
    if not (
        math.isfinite(x0)
        and math.isfinite(y0)
        and math.isfinite(x1)
        and math.isfinite(y1)
        and weight > 0.0
    ):
        return

    raw_dx = x1 - x0
    raw_dy = y1 - y0
    raw_len = math.hypot(raw_dx, raw_dy)
    if raw_len <= 1e-12:
        cos2 = 1.0
        sin2 = 0.0
        cos4 = 1.0
        sin4 = 0.0
    else:
        theta = math.atan2(raw_dy, raw_dx)
        if theta < 0.0:
            theta += math.pi
        if theta >= math.pi:
            theta -= math.pi
        cos2 = math.cos(2.0 * theta)
        sin2 = math.sin(2.0 * theta)
        cos4 = math.cos(4.0 * theta)
        sin4 = math.sin(4.0 * theta)

    t0 = 0.0
    t1 = 1.0
    for edge in range(4):
        if edge == 0:
            p, q = -raw_dx, x0 + 1.0
        elif edge == 1:
            p, q = raw_dx, float(w) - x0
        elif edge == 2:
            p, q = -raw_dy, y0 + 1.0
        else:
            p, q = raw_dy, float(h) - y0
        if abs(p) < 1e-12:
            if q < 0.0:
                return
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return
                if r < t1:
                    t1 = r

    cx0 = x0 + t0 * raw_dx
    cy0 = y0 + t0 * raw_dy
    cx1 = x0 + t1 * raw_dx
    cy1 = y0 + t1 * raw_dy

    steep = abs(cy1 - cy0) > abs(cx1 - cx0)
    if steep:
        cx0, cy0 = cy0, cx0
        cx1, cy1 = cy1, cx1

    if cx0 > cx1:
        cx0, cx1 = cx1, cx0
        cy0, cy1 = cy1, cy0

    sdx = cx1 - cx0
    sdy = cy1 - cy0
    if sdx < 1e-6 and abs(sdy) < 1e-6:
        fx = math.floor(cx0)
        fy = math.floor(cy0)
        tx = cx0 - fx
        ty = cy0 - fy
        ix = int(fx)
        iy = int(fy)
        val = weight * 0.25
        for oy in range(2):
            wy = ty if oy == 1 else (1.0 - ty)
            for ox in range(2):
                wx = tx if ox == 1 else (1.0 - tx)
                px_i = iy + oy if steep else ix + ox
                py_i = ix + ox if steep else iy + oy
                _accum_3layer_pixel(
                    rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
                    px_i, py_i, w, h, val * wx * wy, cos2, sin2, cos4, sin4, is_rare,
                )
        return

    gradient = sdy / sdx if sdx > 1e-9 else 0.0
    secant = min(1.41421356, math.sqrt(1.0 + gradient * gradient))
    eff_w = weight * secant

    xend1 = math.floor(cx0 + 0.5)
    xpxl1 = int(xend1)
    xend2 = math.floor(cx1 + 0.5)
    xpxl2 = int(xend2)

    if xpxl1 == xpxl2:
        xm = 0.5 * (cx0 + cx1)
        ym = 0.5 * (cy0 + cy1)
        fx = math.floor(xm)
        fy = math.floor(ym)
        tx = xm - fx
        ty = ym - fy
        ix = int(fx)
        iy = int(fy)
        cov_tot = eff_w * sdx
        for oy in range(2):
            wy = ty if oy == 1 else (1.0 - ty)
            for ox in range(2):
                wx = tx if ox == 1 else (1.0 - tx)
                px_i = iy + oy if steep else ix + ox
                py_i = ix + ox if steep else iy + oy
                _accum_3layer_pixel(
                    rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
                    px_i, py_i, w, h, cov_tot * wx * wy, cos2, sin2, cos4, sin4, is_rare,
                )
        return

    yend1 = cy0 + gradient * (xend1 - cx0)
    xgap1 = 1.0 - ((cx0 + 0.5) - xend1)
    fy1 = math.floor(yend1)
    ypxl1 = int(fy1)
    fpart1 = yend1 - fy1
    for off, fp in ((0, 1.0 - fpart1), (1, fpart1)):
        cov = fp * xgap1 * eff_w
        px_i = ypxl1 + off if steep else xpxl1
        py_i = xpxl1 if steep else ypxl1 + off
        _accum_3layer_pixel(
            rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
            px_i, py_i, w, h, cov, cos2, sin2, cos4, sin4, is_rare,
        )

    intery = yend1 + gradient

    yend2 = cy1 + gradient * (xend2 - cx1)
    xgap2 = (cx1 + 0.5) - xend2
    fy2 = math.floor(yend2)
    ypxl2 = int(fy2)
    fpart2 = yend2 - fy2
    for off, fp in ((0, 1.0 - fpart2), (1, fpart2)):
        cov = fp * xgap2 * eff_w
        px_i = ypxl2 + off if steep else xpxl2
        py_i = xpxl2 if steep else ypxl2 + off
        _accum_3layer_pixel(
            rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
            px_i, py_i, w, h, cov, cos2, sin2, cos4, sin4, is_rare,
        )

    for x in range(xpxl1 + 1, xpxl2):
        fy = math.floor(intery)
        iy = int(fy)
        fp = intery - fy
        c0 = (1.0 - fp) * eff_w
        c1 = fp * eff_w
        if steep:
            _accum_3layer_pixel(
                rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
                iy, x, w, h, c0, cos2, sin2, cos4, sin4, is_rare,
            )
            _accum_3layer_pixel(
                rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
                iy + 1, x, w, h, c1, cos2, sin2, cos4, sin4, is_rare,
            )
        else:
            _accum_3layer_pixel(
                rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
                x, iy, w, h, c0, cos2, sin2, cos4, sin4, is_rare,
            )
            _accum_3layer_pixel(
                rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
                x, iy + 1, w, h, c1, cos2, sin2, cos4, sin4, is_rare,
            )
        intery += gradient


@numba.njit(cache=True, fastmath=False)
def _rasterize_edge_chunk_3layer_numba(
    rho_e: np.ndarray,
    c2_re: np.ndarray,
    c2_im: np.ndarray,
    c4_re: np.ndarray,
    c4_im: np.ndarray,
    rho_rare: np.ndarray,
    coords_f64: np.ndarray,
    cx_data: float,
    cy_data: float,
    scale: float,
    cx_box: float,
    cy_box: float,
    edge_chunk: np.ndarray,
    rare_node_mask: np.ndarray,
    rare_bridge_child: np.ndarray,
    parent: np.ndarray,
    edge_weight: float,
) -> None:
    """Rasterize one chunk of edges using persistent float64 viewport subtraction."""
    h, w = rho_e.shape
    n_nodes = coords_f64.shape[0]
    m = edge_chunk.shape[0]
    has_rare_masks = (
        rare_node_mask.shape[0] == n_nodes
        and rare_bridge_child.shape[0] == n_nodes
        and parent.shape[0] == n_nodes
    )

    for e in range(m):
        u = int(edge_chunk[e, 0])
        v = int(edge_chunk[e, 1])
        if u < 0 or u >= n_nodes or v < 0 or v >= n_nodes or u == v:
            continue
        x0 = cx_box + (float(coords_f64[u, 0]) - cx_data) * scale
        y0 = cy_box - (float(coords_f64[u, 1]) - cy_data) * scale
        x1 = cx_box + (float(coords_f64[v, 0]) - cx_data) * scale
        y1 = cy_box - (float(coords_f64[v, 1]) - cy_data) * scale

        is_rare = False
        if has_rare_masks:
            if rare_node_mask[u] != 0 and rare_node_mask[v] != 0:
                is_rare = True
            elif parent[v] == u and rare_bridge_child[v] != 0:
                is_rare = True
            elif parent[u] == v and rare_bridge_child[u] != 0:
                is_rare = True

        _wu_line_3layer_f64(
            rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare,
            w, h, x0, y0, x1, y1, edge_weight, is_rare,
        )


@numba.njit(cache=True, fastmath=False)
def _rasterize_node_chunk_3layer_numba(
    rho_v: np.ndarray,
    rho_rare: np.ndarray,
    coords_f64: np.ndarray,
    start_idx: int,
    end_idx: int,
    cx_data: float,
    cy_data: float,
    scale: float,
    cx_box: float,
    cy_box: float,
    node_radius: float,
    rare_node_mask: np.ndarray,
) -> None:
    """Rasterize a chunk of nodes [start_idx, end_idx) as analytical AA disks."""
    if node_radius <= 0.0:
        return
    h, w = rho_v.shape
    n_nodes = coords_f64.shape[0]
    has_rare = rare_node_mask.shape[0] == n_nodes
    ext = node_radius + 0.65
    peak_scale = min(1.0, (node_radius / 0.55) ** 1.35)
    eff_r = max(node_radius, 0.55)

    for i in range(start_idx, end_idx):
        ux = float(coords_f64[i, 0])
        uy = float(coords_f64[i, 1])
        if not (math.isfinite(ux) and math.isfinite(uy)):
            continue
        cx = cx_box + (ux - cx_data) * scale
        cy = cy_box - (uy - cy_data) * scale
        if cx + ext < 0.0 or cx - ext >= float(w) or cy + ext < 0.0 or cy - ext >= float(h):
            continue
        ix0 = max(0, int(math.floor(cx - ext)))
        ix1 = min(w - 1, int(math.ceil(cx + ext)))
        iy0 = max(0, int(math.floor(cy - ext)))
        iy1 = min(h - 1, int(math.ceil(cy + ext)))
        is_rare = has_rare and (rare_node_mask[i] != 0)

        for iy in range(iy0, iy1 + 1):
            dy = float(iy) + 0.5 - cy
            for ix in range(ix0, ix1 + 1):
                dx = float(ix) + 0.5 - cx
                dist = math.sqrt(dx * dx + dy * dy)
                cov = eff_r + 0.5 - dist
                if cov <= 0.0:
                    continue
                if cov > 1.0:
                    cov = 1.0
                w_node = np.float32(cov * peak_scale)
                rho_v[iy, ix] += w_node
                if is_rare:
                    rho_rare[iy, ix] += w_node


@numba.njit(cache=True, fastmath=False)
def _layer1_palette_lab(u: float, is_dark: bool) -> tuple[float, float, float]:
    """Monotonic CIE L* perceptual colormap for Layer 1 mass luminance."""
    uc = min(max(u, 0.0), 1.0)
    if is_dark:
        l_star = 18.0 + 74.0 * uc
        bell = math.sin(math.pi * uc)
        a_star = -14.0 * bell + 6.0 * uc * (1.0 - uc)
        b_star = -36.0 * (bell ** 0.85) - 6.0 * (1.0 - uc)
    else:
        l_star = 86.0 - 70.0 * uc
        bell = math.sin(math.pi * uc)
        a_star = 10.0 * bell
        b_star = -34.0 * (bell ** 0.85) - 4.0 * uc
    return l_star, a_star, b_star


@numba.njit(cache=True, fastmath=False)
def _composite_3layer_numba(
    out_rgb: np.ndarray,
    u_v: np.ndarray,
    u_e: np.ndarray,
    rho_e: np.ndarray,
    c2_re: np.ndarray,
    c2_im: np.ndarray,
    c4_re: np.ndarray,
    c4_im: np.ndarray,
    rho_rare: np.ndarray,
    is_dark: bool,
    bg_r: int,
    bg_g: int,
    bg_b: int,
    jnd_min: float,
    chroma_floor: float,
) -> tuple[int, int]:
    """
    Single-pass streaming pixel compositor in CIE L*a*b* implementing:
      Layer 1: Monotonic L* luminance from (u_v, u_e)
      Layer 2: 4th-order cross-field chroma modulation max(|c2|, |c4|) / (rho_E + eps)
      Layer 3: Top-K structural rarity overlay enforcing CIEDE2000 >= jnd_min.
    Returns `(active_pixels, rare_pixels)`.
    """
    h, w = rho_e.shape
    bg_l, bg_a, bg_b_lab = _srgb_u8_to_lab_scalar(bg_r, bg_g, bg_b)

    if is_dark:
        cand_l = (72.0, 78.0, 56.0, 42.0, 26.0, 88.0)
        cand_a = (46.0, 58.0, 72.0, 66.0, 44.0, -35.0)
        cand_b = (58.0, 62.0, 32.0, -24.0, -48.0, 76.0)
    else:
        cand_l = (48.0, 42.0, 32.0, 58.0, 76.0, 22.0)
        cand_a = (62.0, 68.0, 54.0, -48.0, 44.0, 38.0)
        cand_b = (42.0, 28.0, -44.0, 48.0, 68.0, 24.0)

    active_pixels = 0
    rare_pixels = 0

    for iy in range(h):
        for ix in range(w):
            ue = float(u_e[iy, ix])
            uv = float(u_v[iy, ix])
            re = float(rho_e[iy, ix])
            rr = float(rho_rare[iy, ix])

            u_comb = ue if ue >= 0.72 * uv else 0.72 * uv
            if u_comb <= 0.0 and rr <= 0.05:
                out_rgb[iy, ix, 0] = bg_r
                out_rgb[iy, ix, 1] = bg_g
                out_rgb[iy, ix, 2] = bg_b
                continue

            active_pixels += 1
            if u_comb > 0.0:
                l_base, a_base, b_base = _layer1_palette_lab(u_comb, is_dark)
                if re > 1e-6:
                    m2 = math.hypot(float(c2_re[iy, ix]), float(c2_im[iy, ix]))
                    m4 = math.hypot(float(c4_re[iy, ix]), float(c4_im[iy, ix]))
                    coh = (m2 if m2 >= m4 else m4) / (re + 1e-6)
                    if coh < 0.0:
                        coh = 0.0
                    elif coh > 1.0:
                        coh = 1.0
                    mod = chroma_floor + (1.0 - chroma_floor) * coh
                else:
                    mod = 1.0
                a_base *= mod
                b_base *= mod
                rb_u8, gb_u8, bb_u8 = _lab_to_srgb_u8_scalar(l_base, a_base, b_base)
            else:
                rb_u8, gb_u8, bb_u8 = bg_r, bg_g, bg_b

            if rr <= 0.05:
                out_rgb[iy, ix, 0] = rb_u8
                out_rgb[iy, ix, 1] = gb_u8
                out_rgb[iy, ix, 2] = bb_u8
                continue

            rare_pixels += 1
            ql_b, qa_b, qb_b = _srgb_u8_to_lab_scalar(rb_u8, gb_u8, bb_u8)

            alpha_r = min(1.0, max(0.55, rr / 0.50))
            tl = (1.0 - alpha_r) * ql_b + alpha_r * cand_l[0]
            ta = (1.0 - alpha_r) * qa_b + alpha_r * cand_a[0]
            tb = (1.0 - alpha_r) * qb_b + alpha_r * cand_b[0]
            ro, go, bo = _lab_to_srgb_u8_scalar(tl, ta, tb)
            ql_o, qa_o, qb_o = _srgb_u8_to_lab_scalar(ro, go, bo)
            de_base = _ciede2000_scalar(ql_o, qa_o, qb_o, ql_b, qa_b, qb_b)
            de_bg = _ciede2000_scalar(ql_o, qa_o, qb_o, bg_l, bg_a, bg_b_lab)

            if de_base < jnd_min or de_bg < jnd_min:
                best_min_de = min(de_base, de_bg)
                best_r, best_g, best_b = ro, go, bo
                for k in range(6):
                    rk, gk, bk = _lab_to_srgb_u8_scalar(cand_l[k], cand_a[k], cand_b[k])
                    ql_k, qa_k, qb_k = _srgb_u8_to_lab_scalar(rk, gk, bk)
                    d1 = _ciede2000_scalar(ql_k, qa_k, qb_k, ql_b, qa_b, qb_b)
                    d2 = _ciede2000_scalar(ql_k, qa_k, qb_k, bg_l, bg_a, bg_b_lab)
                    md = d1 if d1 < d2 else d2
                    if md >= jnd_min:
                        best_r, best_g, best_b = rk, gk, bk
                        best_min_de = md
                        break
                    if md > best_min_de:
                        best_min_de = md
                        best_r, best_g, best_b = rk, gk, bk
                ro, go, bo = best_r, best_g, best_b

            out_rgb[iy, ix, 0] = ro
            out_rgb[iy, ix, 1] = go
            out_rgb[iy, ix, 2] = bo

    return active_pixels, rare_pixels


def composite_3layer_perceptual(
    rho_v: np.ndarray,
    rho_e: np.ndarray,
    c2_re: np.ndarray,
    c2_im: np.ndarray,
    c4_re: np.ndarray,
    c4_im: np.ndarray,
    rho_rare: np.ndarray,
    *,
    is_dark: bool = True,
    bg_hex: str = "#0b0f17",
    beta: float = 0.4,
    c0: float = 10.0,
    jnd_min: float = 6.0,
    chroma_floor: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Composite 7 float32 buffers into a uint8 sRGB (H, W, 3) image."""
    bg_r, bg_g, bg_b = _hex_to_rgb_u8(bg_hex)
    calib_e = calibrate_asinh_midrank_cdf(rho_e, beta=beta, c0=c0)
    calib_v = calibrate_asinh_midrank_cdf(rho_v, beta=beta, c0=c0)

    u_e = apply_asinh_midrank_cdf(rho_e, calib_e)
    u_v = apply_asinh_midrank_cdf(rho_v, calib_v)

    h, w = rho_e.shape
    out_rgb = np.empty((h, w, 3), dtype=np.uint8)
    active_pixels, rare_pixels = _composite_3layer_numba(
        out_rgb,
        u_v,
        u_e,
        np.asarray(rho_e, dtype=np.float32),
        np.asarray(c2_re, dtype=np.float32),
        np.asarray(c2_im, dtype=np.float32),
        np.asarray(c4_re, dtype=np.float32),
        np.asarray(c4_im, dtype=np.float32),
        np.asarray(rho_rare, dtype=np.float32),
        bool(is_dark),
        int(bg_r),
        int(bg_g),
        int(bg_b),
        float(jnd_min),
        float(chroma_floor),
    )

    active_e = rho_e[rho_e > 1e-6]
    if active_e.size > 0:
        q10 = float(np.quantile(active_e, 0.10))
        q999 = float(np.quantile(active_e, 0.999))
        dr_rho = float(math.log10(max(q999, 1e-9) / max(q10, 1e-9)))
    else:
        dr_rho = 0.0

    stats = {
        "u_canvas": float(active_pixels / float(max(w * h, 1))),
        "active_pixels": int(active_pixels),
        "rare_pixels": int(rare_pixels),
        "dr_rho": dr_rho,
    }
    return out_rgb, stats


def render_graph_webp_gpu(
    edges_bin_path: Path,
    coords_npy_path: Path,
    full_webp_path: Path,
    thumb_webp_path: Path,
    *,
    size: int = 2048,
    thumb_size: int = 256,
    bg_hex: str = "#0b0f17",
    beta: float = 0.4,
    c0: float = 10.0,
    top_k_rare: int = 2000,
    jnd_min: float = 6.0,
    chroma_floor: float = 0.0,
    node_radius: float = 0.72,
    edge_weight: float = 1.0,
    frame_quantile: float = 0.998,
    pad_frac: float = 0.04,
    webp_quality: int = 60,
    thumb_webp_quality: int = 84,
    webp_method: int = 6,
    backend: str = "gpu",
    render_bin: Path | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """
    Invoke the Rust-native `egraph_render` GPU (`wgpu`) or CPU binary directly on a V1 edge
    list `.bin` and `(V, 2)` `.npy` coordinate file, writing full and thumbnail WebP outputs
    atomically with zero intermediate Python/Numba rasterization or silent fallbacks.
    """
    if backend not in ("gpu", "cpu"):
        raise ValueError(f"Unsupported egraph_render backend: {backend!r} (expected 'gpu' or 'cpu')")
    if int(size) < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    if int(thumb_size) < 1:
        raise ValueError(f"thumb_size must be >= 1, got {thumb_size}")
    if not (0 <= int(webp_quality) <= 100):
        raise ValueError(f"webp_quality must be in 0..=100, got {webp_quality}")
    if not (0 <= int(thumb_webp_quality) <= 100):
        raise ValueError(f"thumb_webp_quality must be in 0..=100, got {thumb_webp_quality}")
    if not (0 <= int(webp_method) <= 6):
        raise ValueError(f"webp_method must be in 0..=6, got {webp_method}")
    binary = Path(render_bin) if render_bin is not None else EGRAPH_RENDER_BIN
    if not binary.is_file():
        raise FileNotFoundError(
            f"Rust renderer binary not found at {binary}; build with "
            "`cargo build --release -p egraph-next-render --bin egraph_render`"
        )

    full_path = Path(full_webp_path)
    thumb_path = Path(thumb_webp_path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    thumb_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(binary),
        "--backend",
        backend,
        "--edges-bin",
        str(edges_bin_path),
        "--coords-npy",
        str(coords_npy_path),
        "--size",
        str(int(size)),
        "--thumb-size",
        str(int(thumb_size)),
        "--bg-hex",
        str(bg_hex),
        "--beta",
        repr(float(beta)),
        "--c0",
        repr(float(c0)),
        "--top-k-rare",
        str(int(top_k_rare)),
        "--jnd-min",
        repr(float(jnd_min)),
        "--chroma-floor",
        repr(float(chroma_floor)),
        "--node-radius",
        repr(float(node_radius)),
        "--edge-weight",
        repr(float(edge_weight)),
        "--frame-quantile",
        repr(float(frame_quantile)),
        "--pad-frac",
        repr(float(pad_frac)),
        "--webp-quality",
        str(int(webp_quality)),
        "--thumb-webp-quality",
        str(int(thumb_webp_quality)),
        "--webp-method",
        str(int(webp_method)),
        "--out-full-webp",
        str(full_path),
        "--out-thumb-webp",
        str(thumb_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise RuntimeError(f"egraph_render ({backend}) failed with code {proc.returncode}: {err_tail}")

    raw_out = proc.stdout.strip()
    if not raw_out:
        raise RuntimeError("egraph_render produced empty stdout; expected JSON render stats")
    payload = json.loads(raw_out.splitlines()[-1])
    return {
        "u_canvas": float(payload["u_canvas"]),
        "dr_rho": float(payload["dr_rho"]),
        "clipped_outliers": int(payload["clipped_outliers"]),
        "active_pixels": int(payload["active_pixels"]),
        "rare_pixels": int(payload["rare_pixels"]),
        "full_bytes": int(payload["full_bytes"]),
        "thumb_bytes": int(payload["thumb_bytes"]),
        "backend": str(payload.get("backend", f"rust-{backend}")),
        "adapter": str(payload.get("adapter", "")),
        "timings_ms": payload.get("timings_ms"),
    }


def _render_graph_webp_numba(
    coords_f64: np.ndarray,
    edges_arr: np.ndarray,
    full_webp_path: Path,
    thumb_webp_path: Path,
    *,
    size: int = 2048,
    thumb_size: int = 256,
    bg_hex: str = "#0b0f17",
    beta: float = 0.4,
    c0: float = 10.0,
    top_k_rare: int = 2000,
    jnd_min: float = 6.0,
    chroma_floor: float = 0.0,
    node_radius: float = 0.72,
    edge_weight: float = 1.0,
    frame_quantile: float = 0.998,
    pad_frac: float = 0.04,
    chunk_size: int = 1_000_000,
    webp_quality: int = 60,
) -> dict[str, Any]:
    """Reference Numba @njit 3-layer perceptual renderer + Pillow WebP export."""
    if not (0 <= int(webp_quality) <= 100):
        raise ValueError(f"webp_quality must be in 0..=100, got {webp_quality}")
    v_lcc = int(coords_f64.shape[0])
    w = int(size)
    h = int(size)

    vp = compute_viewport_transform_f64(
        coords_f64,
        w,
        h,
        pad_frac=float(pad_frac),
        quantile=float(frame_quantile),
    )

    rare_structures = extract_rare_structure_masks(
        v_lcc,
        edges_arr,
        coords_f64=coords_f64,
        top_k_rare=int(top_k_rare),
        chunk_size=int(chunk_size),
    )
    rare_node_mask = rare_structures["rare_node_mask"]
    rare_bridge_child = rare_structures["rare_bridge_child_mask"]
    parent = rare_structures["parent"]

    rho_v = np.zeros((h, w), dtype=np.float32)
    rho_e = np.zeros((h, w), dtype=np.float32)
    c2_re = np.zeros((h, w), dtype=np.float32)
    c2_im = np.zeros((h, w), dtype=np.float32)
    c4_re = np.zeros((h, w), dtype=np.float32)
    c4_im = np.zeros((h, w), dtype=np.float32)
    rho_rare = np.zeros((h, w), dtype=np.float32)

    cx_data = float(vp["cx_data"])
    cy_data = float(vp["cy_data"])
    scale = float(vp["scale"])
    cx_box = float(vp["cx_box"])
    cy_box = float(vp["cy_box"])

    for edge_chunk in _iter_edge_chunks(edges_arr, chunk_size=int(chunk_size)):
        _rasterize_edge_chunk_3layer_numba(
            rho_e,
            c2_re,
            c2_im,
            c4_re,
            c4_im,
            rho_rare,
            coords_f64,
            cx_data,
            cy_data,
            scale,
            cx_box,
            cy_box,
            edge_chunk,
            rare_node_mask,
            rare_bridge_child,
            parent,
            float(edge_weight),
        )

    node_step = max(int(chunk_size), 1)
    for start_idx in range(0, v_lcc, node_step):
        end_idx = min(start_idx + node_step, v_lcc)
        _rasterize_node_chunk_3layer_numba(
            rho_v,
            rho_rare,
            coords_f64,
            start_idx,
            end_idx,
            cx_data,
            cy_data,
            scale,
            cx_box,
            cy_box,
            float(node_radius),
            rare_node_mask,
        )

    rgb_u8, comp_stats = composite_3layer_perceptual(
        rho_v,
        rho_e,
        c2_re,
        c2_im,
        c4_re,
        c4_im,
        rho_rare,
        is_dark=True,
        bg_hex=bg_hex,
        beta=float(beta),
        c0=float(c0),
        jnd_min=float(jnd_min),
        chroma_floor=float(chroma_floor),
    )

    del rho_v, rho_e, c2_re, c2_im, c4_re, c4_im, rho_rare
    del rare_node_mask, rare_bridge_child, parent, rare_structures
    gc.collect()

    full_path = Path(full_webp_path)
    thumb_path = Path(thumb_webp_path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    full_tmp = full_path.with_name(f".{full_path.name}.{os.getpid()}.tmp")
    thumb_tmp = thumb_path.with_name(f".{thumb_path.name}.{os.getpid()}.tmp")
    try:
        img = Image.fromarray(rgb_u8, mode="RGB")
        img.save(full_tmp, format="WEBP", quality=int(webp_quality), method=6)
        os.replace(full_tmp, full_path)

        thumb_img = img.resize(
            (int(thumb_size), int(thumb_size)), Image.Resampling.LANCZOS
        )
        thumb_img.save(thumb_tmp, format="WEBP", quality=84, method=6)
        os.replace(thumb_tmp, thumb_path)
    finally:
        full_tmp.unlink(missing_ok=True)
        thumb_tmp.unlink(missing_ok=True)

    return {
        "u_canvas": float(comp_stats["u_canvas"]),
        "dr_rho": float(comp_stats["dr_rho"]),
        "clipped_outliers": int(vp["clipped_outliers"]),
        "active_pixels": int(comp_stats["active_pixels"]),
        "rare_pixels": int(comp_stats["rare_pixels"]),
        "full_bytes": int(full_path.stat().st_size),
        "thumb_bytes": int(thumb_path.stat().st_size),
        "backend": "numba-cpu",
    }


def render_graph_webp(
    coords_f32: np.ndarray,
    lcc_edges: np.ndarray,
    full_webp_path: Path,
    thumb_webp_path: Path,
    *,
    size: int = 2048,
    thumb_size: int = 256,
    bg_hex: str = "#0b0f17",
    beta: float = 0.4,
    c0: float = 10.0,
    top_k_rare: int = 2000,
    jnd_min: float = 6.0,
    chroma_floor: float = 0.0,
    node_radius: float = 0.72,
    edge_weight: float = 1.0,
    frame_quantile: float = 0.998,
    pad_frac: float = 0.04,
    chunk_size: int = 1_000_000,
    webp_quality: int = 60,
    backend: str = "gpu",
    render_bin: Path | None = None,
) -> dict[str, Any]:
    """
    Render a 3-layer asinh/mid-rank CDF perceptual dark-mode graph visualization
    and export full and thumbnail WebP files atomically.

    Supported explicit backends (fail-fast, zero silent fallback):
    - `"gpu"` (default): Rust-native `wgpu` GPU renderer (`egraph_render --backend gpu`)
    - `"rust-cpu"`: Rust-native CPU reference (`egraph_render --backend cpu`)
    - `"numba"`: Legacy Python/Numba reference implementation
    """
    if backend not in ("gpu", "rust-cpu", "numba"):
        raise ValueError(
            f"Unsupported render backend: {backend!r} (expected 'gpu', 'rust-cpu', or 'numba')"
        )

    coords_f64 = np.ascontiguousarray(coords_f32, dtype=np.float64)
    if coords_f64.ndim != 2 or coords_f64.shape[1] != 2 or coords_f64.shape[0] <= 0:
        raise ValueError(f"Expected (V, 2) non-empty coords, got shape={coords_f64.shape}")

    edges_arr = np.asarray(lcc_edges)
    if edges_arr.ndim != 2 or edges_arr.shape[1] != 2:
        raise ValueError(f"Expected (E, 2) lcc_edges, got shape={edges_arr.shape}")

    finite = np.isfinite(coords_f64[:, 0]) & np.isfinite(coords_f64[:, 1])
    if not np.any(finite):
        raise ValueError("All coordinates are non-finite")

    if backend == "numba":
        return _render_graph_webp_numba(
            coords_f64,
            edges_arr,
            full_webp_path,
            thumb_webp_path,
            size=size,
            thumb_size=thumb_size,
            bg_hex=bg_hex,
            beta=beta,
            c0=c0,
            top_k_rare=top_k_rare,
            jnd_min=jnd_min,
            chroma_floor=chroma_floor,
            node_radius=node_radius,
            edge_weight=edge_weight,
            frame_quantile=frame_quantile,
            pad_frac=pad_frac,
            chunk_size=chunk_size,
            webp_quality=webp_quality,
        )

    from pipeline.mm_loader import write_edge_bin_v1

    v_lcc = int(coords_f64.shape[0])
    edges_u32 = np.ascontiguousarray(edges_arr, dtype=np.uint32)
    rust_backend = "gpu" if backend == "gpu" else "cpu"
    with tempfile.TemporaryDirectory(prefix="egraph_render_") as staging_dir:
        staging = Path(staging_dir)
        edges_bin = staging / "edges.bin"
        coords_npy = staging / "coords.npy"
        write_edge_bin_v1(edges_bin, v_lcc, edges_u32)
        np.save(coords_npy, coords_f64)
        return render_graph_webp_gpu(
            edges_bin,
            coords_npy,
            full_webp_path,
            thumb_webp_path,
            size=size,
            thumb_size=thumb_size,
            bg_hex=bg_hex,
            beta=beta,
            c0=c0,
            top_k_rare=top_k_rare,
            jnd_min=jnd_min,
            chroma_floor=chroma_floor,
            node_radius=node_radius,
            edge_weight=edge_weight,
            frame_quantile=frame_quantile,
            pad_frac=pad_frac,
            webp_quality=webp_quality,
            backend=rust_backend,
            render_bin=render_bin,
        )
