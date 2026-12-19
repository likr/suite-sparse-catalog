"""Build DINOv2 D4 embeddings, UMAP/Grid map, WebP sprite atlas, and catalog.json."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
if "numba" not in sys.modules:
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import inspect
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import umap
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.dinov2 import (
    extract_d4_embeddings_batch,
    get_mps_device,
    load_dinov2_vits14,
)
from pipeline.ssstats import MatrixEntry, load_ssstats

LOGGER = logging.getLogger("pipeline.build_map")
BG_RGB = (11, 15, 23)  # #0b0f17
UMAP_N_NEIGHBORS = 40
UMAP_MIN_DIST = 0.22
UMAP_METRIC = "cosine"
UMAP_RANDOM_STATE = 42


@dataclass(frozen=True)
class RenderedItem:
    entry: MatrixEntry
    manifest: dict[str, Any]
    telemetry: dict[str, Any]
    thumb_path: Path
    full_path: Path


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, allow_nan=False)
            fp.write("\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_save_image(image: Image.Image, path: Path, **save_kwargs: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}{path.suffix}")
    try:
        image.save(tmp_path, **save_kwargs)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_save_npz(path: Path, slugs: list[str], embeddings: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as fp:
            np.savez(
                fp,
                slugs=np.asarray(slugs),
                embeddings=np.ascontiguousarray(embeddings, dtype=np.float32),
            )
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_latest_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Parse append-only `work/manifest.jsonl`, keeping the latest record per matrix ID."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    latest: dict[str, dict[str, Any]] = {}
    with open(manifest_path, "r", encoding="utf-8") as fp:
        for line_no, raw_line in enumerate(fp, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {manifest_path}:{line_no}: {exc}") from exc
            matrix_id = record.get("id")
            if not isinstance(matrix_id, str) or not matrix_id:
                raise ValueError(f"Missing matrix id at {manifest_path}:{line_no}")
            latest[matrix_id] = record
    return latest


def collect_catalog_records(
    ssstats_entries: list[MatrixEntry],
    latest_manifest: dict[str, dict[str, Any]],
    telemetry_dir: Path,
    thumbs_dir: Path,
    full_dir: Path,
) -> tuple[list[RenderedItem], list[dict[str, str]], int]:
    """Partition `ssstats` entries into valid rendered items, skipped items, and failed count."""
    rendered: list[RenderedItem] = []
    skipped: list[dict[str, str]] = []
    failed_count = 0

    required_telemetry_keys = (
        "num_nodes",
        "num_edges",
        "opt_ms",
        "prep_ms",
        "total_ms",
        "peak_host_prep_bytes",
        "metal_allocated_bytes",
    )

    for entry in ssstats_entries:
        rec = latest_manifest.get(entry.id)
        if rec is None:
            continue

        status = rec.get("status")
        if status == "skipped":
            skipped.append(
                {
                    "id": entry.id,
                    "group": entry.group,
                    "name": entry.name,
                    "reason": str(rec.get("reason") or "skipped"),
                }
            )
            continue

        if status == "failed":
            failed_count += 1
            continue

        if status != "ok":
            LOGGER.warning("Unknown manifest status %r for %s; counting as failed", status, entry.id)
            failed_count += 1
            continue

        thumb_path = thumbs_dir / f"{entry.slug}.webp"
        full_path = full_dir / f"{entry.slug}.webp"
        telemetry_path = telemetry_dir / f"{entry.slug}.json"

        if (
            not thumb_path.is_file()
            or thumb_path.stat().st_size == 0
            or not full_path.is_file()
            or full_path.stat().st_size == 0
            or not telemetry_path.is_file()
            or telemetry_path.stat().st_size == 0
        ):
            LOGGER.warning("Missing output artifacts for ok matrix %s; counting as failed", entry.id)
            failed_count += 1
            continue

        try:
            with open(telemetry_path, "r", encoding="utf-8") as fp:
                telemetry = json.load(fp)
            if not isinstance(telemetry, dict) or not all(k in telemetry for k in required_telemetry_keys):
                raise ValueError("Missing required telemetry keys")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            LOGGER.warning("Invalid telemetry JSON for %s (%s); counting as failed", entry.id, exc)
            failed_count += 1
            continue

        rendered.append(
            RenderedItem(
                entry=entry,
                manifest=rec,
                telemetry=telemetry,
                thumb_path=thumb_path,
                full_path=full_path,
            )
        )

    return rendered, skipped, failed_count


def compute_or_load_embeddings(
    rendered: list[RenderedItem],
    weights_path: Path,
    features_cache_path: Path,
    recompute: bool = False,
) -> np.ndarray:
    """Load cached DINOv2 D4 embeddings or compute missing/all vectors on MPS."""
    slugs = [item.entry.slug for item in rendered]
    cached_map: dict[str, np.ndarray] = {}
    cache_order_matches = False

    if not recompute and features_cache_path.is_file():
        with np.load(features_cache_path, allow_pickle=False) as data:
            if "slugs" in data and "embeddings" in data:
                cached_slugs = [str(s) for s in data["slugs"].tolist()]
                cached_embs = np.asarray(data["embeddings"], dtype=np.float32)
                if cached_embs.ndim == 2 and cached_embs.shape == (len(cached_slugs), 384):
                    cache_order_matches = cached_slugs == slugs
                    for idx, slug in enumerate(cached_slugs):
                        vec = cached_embs[idx]
                        norm = float(np.linalg.norm(vec))
                        if np.all(np.isfinite(vec)) and norm > 1e-8:
                            if abs(norm - 1.0) <= 1e-5:
                                cached_map[slug] = vec.astype(np.float32, copy=False)
                            else:
                                cached_map[slug] = (vec / norm).astype(np.float32, copy=False)

    missing_indices = [i for i, slug in enumerate(slugs) if slug not in cached_map]
    embeddings = np.empty((len(rendered), 384), dtype=np.float32)

    for i, slug in enumerate(slugs):
        if slug in cached_map:
            embeddings[i] = cached_map[slug]

    if missing_indices:
        device = get_mps_device()
        model = load_dinov2_vits14(weights_path, device)
        missing_paths = [rendered[i].thumb_path for i in missing_indices]
        LOGGER.info(
            "Extracting DINOv2 D4 embeddings on %s for %d/%d matrices",
            device,
            len(missing_indices),
            len(rendered),
        )
        extracted = extract_d4_embeddings_batch(model, missing_paths, device, images_per_batch=4)
        for offset, orig_idx in enumerate(missing_indices):
            embeddings[orig_idx] = extracted[offset]

    if missing_indices or recompute or not cache_order_matches:
        _atomic_save_npz(features_cache_path, slugs, embeddings)

    if embeddings.shape != (len(rendered), 384) or not np.all(np.isfinite(embeddings)):
        raise RuntimeError(f"Invalid embedding matrix shape/finiteness: {embeddings.shape}")
    return embeddings


def compute_top_similar(
    rendered: list[RenderedItem],
    embeddings: np.ndarray,
    top_k: int = 8,
) -> list[list[dict[str, Any]]]:
    """Compute Top-K cosine similarity neighbors sorted by `(-score, slug)` excluding self."""
    k_count = len(rendered)
    if k_count <= 1:
        return [[] for _ in range(k_count)]

    emb = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)

    slugs = [item.entry.slug for item in rendered]
    limit = min(top_k, k_count - 1)
    top_lists: list[list[dict[str, Any]]] = []
    for i in range(k_count):
        candidates = [
            (j, float(sim[i, j]))
            for j in range(k_count)
            if j != i
        ]
        candidates.sort(key=lambda pair: (-pair[1], slugs[pair[0]]))
        top_lists.append(
            [
                {
                    "id": rendered[j].entry.id,
                    "score": round(score, 6),
                }
                for j, score in candidates[:limit]
            ]
        )
    return top_lists


def compress_radial_outliers(
    coords: np.ndarray,
    fence_iqr: float = 2.0,
    excess_scale: float = 0.30,
) -> np.ndarray:
    """Smoothly compress extreme radial outlier islands without perturbing bulk points."""
    if not math.isfinite(fence_iqr) or fence_iqr < 0.0:
        raise ValueError(f"fence_iqr must be finite and >= 0, got {fence_iqr}")
    if not math.isfinite(excess_scale) or excess_scale <= 0.0:
        raise ValueError(f"excess_scale must be finite and > 0, got {excess_scale}")
    pos = np.array(coords, dtype=np.float64, copy=True)
    if pos.shape[0] < 10:
        return pos

    med = np.median(pos, axis=0)
    vec = pos - med
    r = np.hypot(vec[:, 0], vec[:, 1])
    q25, q75 = np.percentile(r, [25.0, 75.0])
    if float(q75) <= 1e-12:
        return pos

    iqr = max(float(q75 - q25), float(q75) * 0.1)
    r_fence = float(q75) + fence_iqr * iqr
    r_excess_max = max(float(q75) * excess_scale, iqr * 0.5)
    mask = r > r_fence
    if np.any(mask):
        over = r[mask] - r_fence
        new_r = r_fence + r_excess_max * np.log1p(over / r_excess_max)
        scale = new_r / np.maximum(r[mask], 1e-12)
        pos[mask] = med + vec[mask] * scale[:, None]
    return pos


def balance_asymmetric_tails(
    coords: np.ndarray,
    bulk_percentile: float = 90.0,
    tail_cap_mult: float = 1.45,
) -> np.ndarray:
    """Symmetrically balance asymmetric bulk/outlier tails around the median per axis."""
    if not math.isfinite(bulk_percentile) or not (0.0 < bulk_percentile < 100.0):
        raise ValueError(f"bulk_percentile must be finite and in (0, 100), got {bulk_percentile}")
    if not math.isfinite(tail_cap_mult) or tail_cap_mult <= 1.0:
        raise ValueError(f"tail_cap_mult must be finite and > 1.0, got {tail_cap_mult}")
    pos = np.array(coords, dtype=np.float64, copy=True)
    if pos.shape[0] < 10:
        return pos

    med = np.median(pos, axis=0)
    out = np.empty_like(pos)
    for ax in (0, 1):
        d_ax = pos[:, ax] - med[ax]
        neg = -d_ax[d_ax < 0.0]
        pos_d = d_ax[d_ax > 0.0]
        if neg.size == 0 or pos_d.size == 0:
            out[:, ax] = d_ax
            continue
        q_neg = float(np.percentile(neg, bulk_percentile))
        q_pos = float(np.percentile(pos_d, bulk_percentile))
        if q_neg <= 1e-12 or q_pos <= 1e-12:
            out[:, ax] = d_ax
            continue

        target_bulk = 0.5 * (q_neg + q_pos)
        target_cap = target_bulk * tail_cap_mult
        slack = target_cap - target_bulk
        out[:, ax] = 0.0
        for sign, mask, q_side in ((-1.0, d_ax < 0.0, q_neg), (1.0, d_ax > 0.0, q_pos)):
            scale = max(0.5, min(2.0, target_bulk / q_side))
            vals = np.abs(d_ax[mask]) * scale
            over = vals > target_bulk
            if np.any(over):
                vals[over] = target_bulk + slack * np.tanh((vals[over] - target_bulk) / slack)
            out[mask, ax] = sign * vals
    return out


def normalize_aspect_preserving(
    coords: np.ndarray,
    low: float = 0.06,
    high: float = 0.94,
    max_aspect_squeeze: float = 1.0,
) -> np.ndarray:
    """Normalize into `[low, high]^2` centered at the midpoint, optionally easing minor-axis squeeze."""
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        raise ValueError(f"low ({low}) and high ({high}) must be finite with low <= high")
    if not math.isfinite(max_aspect_squeeze) or max_aspect_squeeze < 1.0:
        raise ValueError(f"max_aspect_squeeze must be finite and >= 1.0, got {max_aspect_squeeze}")
    out = np.empty_like(coords, dtype=np.float64)
    if coords.shape[0] == 0:
        return out
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    span_x = float(maxs[0] - mins[0])
    span_y = float(maxs[1] - mins[1])
    span = max(span_x, span_y)
    cx = 0.5 * float(mins[0] + maxs[0])
    cy = 0.5 * float(mins[1] + maxs[1])
    target_span = high - low
    mid = 0.5 * (low + high)
    if span > 1e-12:
        sx = target_span / span
        sy = target_span / span
        if max_aspect_squeeze > 1.0 and span_x > 1e-12 and span_y > 1e-12:
            if span_x < span_y:
                sx = min(target_span / span_x, sy * max_aspect_squeeze)
            elif span_y < span_x:
                sy = min(target_span / span_y, sx * max_aspect_squeeze)
        out[:, 0] = mid + (coords[:, 0] - cx) * sx
        out[:, 1] = mid + (coords[:, 1] - cy) * sy
    else:
        out.fill(mid)
    return out


def relax_box_overlaps(
    coords: np.ndarray,
    iterations: int = 500,
    damping: float = 0.50,
    clamp_low: float = 0.03,
    clamp_high: float = 0.97,
) -> np.ndarray:
    """Deterministic pairwise box-overlap relaxation with symmetric re-centering in `[0, 1]^2`."""
    if iterations < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    if not math.isfinite(damping) or damping <= 0.0:
        raise ValueError(f"damping must be finite and > 0, got {damping}")
    if not (math.isfinite(clamp_low) and math.isfinite(clamp_high)) or clamp_low > clamp_high:
        raise ValueError(
            f"clamp_low ({clamp_low}) and clamp_high ({clamp_high}) must be finite with clamp_low <= clamp_high"
        )
    pos = np.array(coords, dtype=np.float64, copy=True)
    k_count = pos.shape[0]
    if k_count <= 1:
        return np.clip(pos, clamp_low, clamp_high)

    box_size = min(0.055, 0.78 / math.sqrt(max(k_count, 1)))
    target_box = box_size + 1e-6
    step_cap = box_size * 0.50
    momentum_beta = 0.45
    use_kdtree = k_count > 512
    tri_i, tri_j = (np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)) if use_kdtree else np.triu_indices(k_count, k=1)
    avail = clamp_high - clamp_low
    mid = 0.5 * (clamp_low + clamp_high)
    vel = np.zeros_like(pos)

    for _ in range(iterations):
        if use_kdtree:
            pairs = cKDTree(pos).query_pairs(r=box_size, p=np.inf, output_type="ndarray")
            if pairs.shape[0] == 0:
                break
            cand_i = pairs[:, 0]
            cand_j = pairs[:, 1]
            dx = pos[cand_j, 0] - pos[cand_i, 0]
            dy = pos[cand_j, 1] - pos[cand_i, 1]
            overlap_mask = (np.abs(dx) < box_size) & (np.abs(dy) < box_size)
            if not np.any(overlap_mask):
                break
            ii = cand_i[overlap_mask]
            jj = cand_j[overlap_mask]
            odx = dx[overlap_mask]
            ody = dy[overlap_mask]
        else:
            dx = pos[tri_j, 0] - pos[tri_i, 0]
            dy = pos[tri_j, 1] - pos[tri_i, 1]
            overlap_mask = (np.abs(dx) < box_size) & (np.abs(dy) < box_size)
            if not np.any(overlap_mask):
                break
            ii = tri_i[overlap_mask]
            jj = tri_j[overlap_mask]
            odx = dx[overlap_mask]
            ody = dy[overlap_mask]
        dist = np.hypot(odx, ody)

        ux = np.empty_like(dist)
        uy = np.empty_like(dist)

        zero_mask = dist < 1e-9
        nz_mask = ~zero_mask
        if np.any(nz_mask):
            ux[nz_mask] = odx[nz_mask] / dist[nz_mask]
            uy[nz_mask] = ody[nz_mask] / dist[nz_mask]
        if np.any(zero_mask):
            hashed = ((ii[zero_mask] * 1315423911 + jj[zero_mask] * 2654435761) & 0xFFFFFFFF).astype(
                np.float64
            )
            theta = (2.0 * math.pi / 4294967296.0) * hashed
            ux[zero_mask] = np.cos(theta)
            uy[zero_mask] = np.sin(theta)

        abs_ux = np.abs(ux)
        abs_uy = np.abs(uy)
        tx = np.where(abs_ux > 1e-12, (target_box - np.abs(odx)) / np.maximum(abs_ux, 1e-12), np.inf)
        ty = np.where(abs_uy > 1e-12, (target_box - np.abs(ody)) / np.maximum(abs_uy, 1e-12), np.inf)
        sep_needed = np.minimum(tx, ty)

        push = 0.5 * damping * sep_needed
        delta = np.stack((ux * push, uy * push), axis=1)
        disp = np.zeros_like(pos)
        np.add.at(disp, ii, -delta)
        np.add.at(disp, jj, delta)

        # Cap per-node displacement and apply adaptive-restart momentum to clear wide dense clusters
        # without oscillation or neighbor crossover.
        step_norm = np.hypot(disp[:, 0], disp[:, 1])
        too_big = step_norm > step_cap
        if np.any(too_big):
            disp[too_big] *= (step_cap / step_norm[too_big])[:, None]

        dot = vel[:, 0] * disp[:, 0] + vel[:, 1] * disp[:, 1]
        vel[dot <= 0.0] = 0.0
        vel = momentum_beta * vel + disp
        pos = pos + vel

        # Re-center symmetrically inside [clamp_low, clamp_high] so expansion never piles on one wall.
        mins = pos.min(axis=0)
        maxs = pos.max(axis=0)
        for axis in (0, 1):
            span = float(maxs[axis] - mins[axis])
            if span <= avail:
                if mins[axis] < clamp_low:
                    pos[:, axis] += clamp_low - float(mins[axis])
                elif maxs[axis] > clamp_high:
                    pos[:, axis] -= float(maxs[axis]) - clamp_high
            else:
                center = 0.5 * float(mins[axis] + maxs[axis])
                pos[:, axis] += mid - center
                pos[:, axis] = np.clip(pos[:, axis], clamp_low, clamp_high)

    mins = pos.min(axis=0)
    maxs = pos.max(axis=0)
    pos[:, 0] += mid - 0.5 * float(mins[0] + maxs[0])
    pos[:, 1] += mid - 0.5 * float(mins[1] + maxs[1])
    return np.clip(pos, clamp_low, clamp_high)


def compute_umap_layout(embeddings: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute UMAP 2D coordinates, tame extreme outliers, normalize, and relax overlaps."""
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got shape {embeddings.shape}")
    k_count = embeddings.shape[0]
    if k_count == 0:
        return np.empty((0, 2), dtype=np.float64), 0
    eff_neighbors = min(UMAP_N_NEIGHBORS, max(2, k_count - 1))
    init_mode = "random" if k_count < 4 else "spectral"

    if k_count == 1:
        raw_coords = np.array([[0.0, 0.0]], dtype=np.float64)
    elif k_count == 2:
        raw_coords = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    else:
        umap_kwargs: dict[str, Any] = {
            "n_neighbors": eff_neighbors,
            "min_dist": UMAP_MIN_DIST,
            "metric": UMAP_METRIC,
            "init": init_mode,
            "random_state": UMAP_RANDOM_STATE,
            "n_jobs": 1,
        }
        if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
            umap_kwargs["compatibility_layout"] = True
        reducer = umap.UMAP(**umap_kwargs)
        raw_coords = np.asarray(reducer.fit_transform(embeddings), dtype=np.float64)

    if raw_coords.shape != (k_count, 2) or not np.all(np.isfinite(raw_coords)):
        raise RuntimeError(f"UMAP produced invalid coordinates: shape={raw_coords.shape}")

    tamed = compress_radial_outliers(raw_coords)
    balanced = balance_asymmetric_tails(tamed)
    normalized = normalize_aspect_preserving(
        balanced,
        low=0.08,
        high=0.92,
        max_aspect_squeeze=1.15,
    )
    relaxed = relax_box_overlaps(
        normalized,
        iterations=3000,
        damping=0.50,
        clamp_low=0.03,
        clamp_high=0.97,
    )
    return relaxed, eff_neighbors


def assign_grid_positions(umap_coords: np.ndarray) -> tuple[list[tuple[int, int]], int, int]:
    """Solve optimal 2D lattice assignment via `scipy.optimize.linear_sum_assignment`."""
    k_count = umap_coords.shape[0]
    grid_cols = math.ceil(math.sqrt(k_count))
    grid_rows = math.ceil(k_count / grid_cols)
    n_cells = grid_cols * grid_rows

    cell_indices = np.arange(n_cells)
    cell_cols = cell_indices % grid_cols
    cell_rows = cell_indices // grid_cols
    centers = np.stack(
        [
            (cell_cols + 0.5) / grid_cols,
            (cell_rows + 0.5) / grid_rows,
        ],
        axis=1,
    )

    diff = umap_coords[:, None, :] - centers[None, :, :]
    cost = np.sum(diff * diff, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)

    if len(row_ind) != k_count or not np.array_equal(row_ind, np.arange(k_count)):
        raise RuntimeError("Grid linear_sum_assignment failed to match all matrices")

    assigned = [(int(c % grid_cols), int(c // grid_cols)) for c in col_ind.tolist()]
    if len(set(assigned)) != k_count:
        raise RuntimeError("Duplicate (col, row) assignments detected in grid layout")
    return assigned, grid_cols, grid_rows


def build_sprite_atlas(
    rendered: list[RenderedItem],
    atlas_path: Path,
    tile_size: int = 128,
    quality: int = 84,
) -> tuple[int, int]:
    """Build WebP sprite atlas of square LANCZOS tiles filled with `#0b0f17`."""
    return build_sprite_atlas_tier_from_paths(
        [item.thumb_path for item in rendered],
        atlas_path,
        tile_size=tile_size,
        quality=quality,
    )


def build_sprite_atlas_tier_from_paths(
    thumb_paths: list[Path],
    atlas_path: Path,
    tile_size: int,
    quality: int = 84,
) -> tuple[int, int]:
    """Build a WebP sprite atlas tier directly from ordered thumbnail paths."""
    if not thumb_paths:
        raise ValueError("thumb_paths must be non-empty")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    k_count = len(thumb_paths)
    atlas_cols = math.ceil(math.sqrt(k_count))
    atlas_rows = math.ceil(k_count / atlas_cols)
    canvas = Image.new("RGB", (atlas_cols * tile_size, atlas_rows * tile_size), BG_RGB)

    for idx, thumb_path in enumerate(thumb_paths):
        with Image.open(thumb_path) as thumb:
            tile = thumb.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        x = (idx % atlas_cols) * tile_size
        y = (idx // atlas_cols) * tile_size
        canvas.paste(tile, (x, y))

    _atomic_save_image(canvas, atlas_path, format="WEBP", quality=quality, method=6)
    return atlas_cols, atlas_rows


def build_umap_preview(
    rendered: list[RenderedItem],
    umap_coords: np.ndarray,
    preview_path: Path,
    canvas_size: int = 1600,
    tile_size: int = 48,
) -> None:
    """Render overview PNG of relaxed UMAP layout with `48x48` thumbnails."""
    canvas = Image.new("RGB", (canvas_size, canvas_size), BG_RGB)
    half = tile_size // 2
    max_origin = canvas_size - tile_size

    for idx, item in enumerate(rendered):
        with Image.open(item.thumb_path) as thumb:
            tile = thumb.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        cx = int(round(float(umap_coords[idx, 0]) * canvas_size)) - half
        cy = int(round(float(umap_coords[idx, 1]) * canvas_size)) - half
        cx = max(0, min(max_origin, cx))
        cy = max(0, min(max_origin, cy))
        canvas.paste(tile, (cx, cy))

    _atomic_save_image(canvas, preview_path, format="PNG")


def _normalize_residency(value: Any) -> str:
    """Normalize memory residency string to PascalCase (`InCore` / `OutOfCore`)."""
    raw = str(value or "").strip()
    low = raw.lower()
    if low in ("outofcore", "out-of-core", "out_of_core", "ooc"):
        return "OutOfCore"
    if low in ("incore", "in-core", "in_core", ""):
        return "InCore"
    return raw


def build_catalog_payload(
    ssstats_entries: list[MatrixEntry],
    rendered: list[RenderedItem],
    skipped: list[dict[str, str]],
    failed_count: int,
    umap_coords: np.ndarray,
    eff_neighbors: int,
    grid_positions: list[tuple[int, int]],
    grid_cols: int,
    grid_rows: int,
    atlas_cols: int,
    atlas_rows: int,
    top_similar: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Assemble `web/public/data/catalog.json` dictionary."""
    matrices_json: list[dict[str, Any]] = []
    for idx, item in enumerate(rendered):
        entry = item.entry
        tel = item.telemetry
        man = item.manifest
        eff_cfg = tel.get("effective_config")
        if not isinstance(eff_cfg, dict):
            eff_cfg = {}
        col, row = grid_positions[idx]
        method_val = str(eff_cfg.get("method") or tel.get("method") or "rn-tsnet")
        backend_val = str(eff_cfg.get("backend") or tel.get("backend") or "metal")
        residency_val = _normalize_residency(eff_cfg.get("residency") or tel.get("residency"))

        matrices_json.append(
            {
                "id": entry.id,
                "slug": entry.slug,
                "group": entry.group,
                "name": entry.name,
                "kind": entry.kind,
                "nrows": int(entry.nrows),
                "ncols": int(entry.ncols),
                "nnz": int(entry.nnz),
                "isBipartite": bool(entry.nrows != entry.ncols),
                "isReal": bool(entry.is_real),
                "isBinary": bool(entry.is_binary),
                "is2d3d": bool(entry.is_2d3d),
                "isSpd": bool(entry.is_spd),
                "patternSymmetry": float(entry.pattern_symmetry),
                "numericSymmetry": float(entry.numeric_symmetry),
                "vLcc": int(tel["num_nodes"]),
                "eLcc": int(tel["num_edges"]),
                "rawComponents": int(man.get("raw_components") or 1),
                "layout": {
                    "method": method_val,
                    "backend": backend_val,
                    "residency": residency_val,
                    "optMs": float(tel["opt_ms"]),
                    "prepMs": float(tel["prep_ms"]),
                    "totalMs": float(tel["total_ms"]),
                    "peakRssMb": round(float(tel["peak_host_prep_bytes"]) / 1048576.0, 2),
                    "metalAllocMb": round(float(tel["metal_allocated_bytes"]) / 1048576.0, 2),
                },
                "umap": {
                    "x": round(float(umap_coords[idx, 0]), 6),
                    "y": round(float(umap_coords[idx, 1]), 6),
                },
                "grid": {
                    "col": int(col),
                    "row": int(row),
                },
                "atlasIndex": int(idx),
                "topSimilar": top_similar[idx],
                "thumbUrl": f"images/thumbs/{entry.slug}.webp",
                "fullUrl": f"images/full/{entry.slug}.webp",
                "suiteSparseUrl": entry.page_url,
            }
        )

    has_multilevel = any(
        "multilevel" in m["layout"]["method"].lower() or m["layout"]["residency"] == "OutOfCore"
        for m in matrices_json
    )
    summary_method = (
        "DegTether Cauchy (Metal in-core, seed=42, iters=2000, k2=32, spring=0.18/q=2, "
        "coercive=0.04, lr_div=2.0, bridge-reattach=2.5/0.02, refine=2) + "
        "OOC Multilevel (Metal out-of-core for large-V graphs, iters=120, k2=32, lr_div=2.0, refine=2)"
        if has_multilevel
        else "DegTether Cauchy (Metal in-core, seed=42, iters=2000, k2=32, spring=0.18/q=2, coercive=0.04, lr_div=2.0, bridge-reattach=2.5/0.02, refine=2, wgpu render)"
    )

    return {
        "version": 1,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": {
            "totalMatched": len(ssstats_entries),
            "renderedCount": len(rendered),
            "skippedCount": len(skipped),
            "failedCount": int(failed_count),
            "groupsCount": len({item.entry.group for item in rendered}),
            "kindsCount": len({item.entry.kind for item in rendered}),
            "method": summary_method,
            "embedding": "DINOv2 ViT-S/14 + D4 (8-way dihedral mean, 384-d L2)",
            "umapParams": {
                "nNeighbors": int(eff_neighbors),
                "minDist": UMAP_MIN_DIST,
                "metric": UMAP_METRIC,
                "randomState": UMAP_RANDOM_STATE,
            },
        },
        "atlas": {
            "url": "images/atlas_128.webp",
            "tileSize": 128,
            "cols": int(atlas_cols),
            "rows": int(atlas_rows),
        },
        "grid": {
            "cols": int(grid_cols),
            "rows": int(grid_rows),
        },
        "matrices": matrices_json,
        "skipped": skipped,
    }


def build_map(
    repo_root: Path = REPO_ROOT,
    *,
    ssstats_path: Path | None = None,
    manifest_path: Path | None = None,
    telemetry_dir: Path | None = None,
    thumbs_dir: Path | None = None,
    full_dir: Path | None = None,
    weights_path: Path | None = None,
    features_cache_path: Path | None = None,
    atlas_out: Path | None = None,
    preview_out: Path | None = None,
    catalog_out: Path | None = None,
    recompute_features: bool = False,
) -> dict[str, Any]:
    """Run the full M2 DINOv2 + UMAP + Grid + Atlas + Catalog pipeline."""
    ssstats_path = ssstats_path or repo_root / "work" / "cache" / "ssstats.csv"
    manifest_path = manifest_path or repo_root / "work" / "manifest.jsonl"
    telemetry_dir = telemetry_dir or repo_root / "work" / "telemetry"
    thumbs_dir = thumbs_dir or repo_root / "web" / "public" / "images" / "thumbs"
    full_dir = full_dir or repo_root / "web" / "public" / "images" / "full"
    weights_path = weights_path or repo_root / "work" / "cache" / "dinov2_vits14_pretrain.pth"
    features_cache_path = (
        features_cache_path or repo_root / "work" / "features" / "dinov2_d4_embeddings.npz"
    )
    atlas_out = atlas_out or repo_root / "web" / "public" / "images" / "atlas_128.webp"
    preview_out = preview_out or repo_root / "work" / "debug" / "umap_preview.png"
    catalog_out = catalog_out or repo_root / "web" / "public" / "data" / "catalog.json"

    ssstats_entries = load_ssstats(ssstats_path, refresh=False)
    latest_manifest = load_latest_manifest(manifest_path)
    rendered, skipped, failed_count = collect_catalog_records(
        ssstats_entries,
        latest_manifest,
        telemetry_dir=telemetry_dir,
        thumbs_dir=thumbs_dir,
        full_dir=full_dir,
    )
    if not rendered:
        raise RuntimeError("No valid rendered matrices found; cannot build catalog map")

    embeddings = compute_or_load_embeddings(
        rendered,
        weights_path=weights_path,
        features_cache_path=features_cache_path,
        recompute=recompute_features,
    )
    top_similar = compute_top_similar(rendered, embeddings, top_k=8)
    umap_coords, eff_neighbors = compute_umap_layout(embeddings)
    grid_positions, grid_cols, grid_rows = assign_grid_positions(umap_coords)
    atlas_cols, atlas_rows = build_sprite_atlas(rendered, atlas_out, tile_size=128)
    thumb_paths = [item.thumb_path for item in rendered]
    for mip_tile in (64, 32):
        mip_path = atlas_out.with_name(f"atlas_{mip_tile}.webp")
        build_sprite_atlas_tier_from_paths(thumb_paths, mip_path, tile_size=mip_tile)
    build_umap_preview(rendered, umap_coords, preview_out, canvas_size=1600, tile_size=48)

    catalog = build_catalog_payload(
        ssstats_entries=ssstats_entries,
        rendered=rendered,
        skipped=skipped,
        failed_count=failed_count,
        umap_coords=umap_coords,
        eff_neighbors=eff_neighbors,
        grid_positions=grid_positions,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        atlas_cols=atlas_cols,
        atlas_rows=atlas_rows,
        top_similar=top_similar,
    )
    _atomic_write_json(catalog_out, catalog)
    LOGGER.info(
        "Built catalog map: rendered=%d skipped=%d failed=%d atlas=%dx%d",
        len(rendered),
        len(skipped),
        failed_count,
        atlas_cols,
        atlas_rows,
    )
    return catalog


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build DINOv2 D4 embeddings, UMAP/Grid map, atlas_128.webp, and catalog.json."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--ssstats", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--telemetry-dir", type=Path, default=None)
    parser.add_argument("--thumbs-dir", type=Path, default=None)
    parser.add_argument("--full-dir", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--features-cache", type=Path, default=None)
    parser.add_argument("--atlas-out", type=Path, default=None)
    parser.add_argument("--preview-out", type=Path, default=None)
    parser.add_argument("--catalog-out", type=Path, default=None)
    parser.add_argument(
        "--recompute-features",
        action="store_true",
        help="Recompute all DINOv2 D4 embeddings instead of using cached .npz entries.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    build_map(
        repo_root=args.repo_root.resolve(),
        ssstats_path=args.ssstats,
        manifest_path=args.manifest,
        telemetry_dir=args.telemetry_dir,
        thumbs_dir=args.thumbs_dir,
        full_dir=args.full_dir,
        weights_path=args.weights,
        features_cache_path=args.features_cache,
        atlas_out=args.atlas_out,
        preview_out=args.preview_out,
        catalog_out=args.catalog_out,
        recompute_features=args.recompute_features,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
