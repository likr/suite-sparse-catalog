"""Generate grid-based OGP and high-resolution SNS share images from catalog.json."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOGGER = logging.getLogger("pipeline.build_social_assets")

BG_RGB = (11, 15, 23)  # #0b0f17
PILL_FILL_RGBA = (21, 30, 46, 235)  # #151e2e
PILL_BORDER_RGBA = (56, 189, 248, 86)  # subtle cyan border
DIVIDER_RGBA = (148, 163, 184, 42)
TILE_BORDER_RGB = (32, 41, 56)  # #202938 (slate-400 @ 14% over #0b0f17)
TEXT_PRIMARY_RGBA = (248, 250, 252, 255)  # #f8fafc
TEXT_SECONDARY_RGBA = (226, 232, 240, 255)  # #e2e8f0
TEXT_MUTED_RGBA = (148, 163, 184, 255)  # #94a3b8
TEXT_FOOTER_RGBA = (132, 148, 170, 255)  # readable muted footer
ACCENT_CYAN_RGBA = (56, 189, 248, 255)  # #38bdf8
ACCENT_AMBER_RGBA = (245, 158, 11, 255)  # #f59e0b
EMBLEM_STROKE_RGBA = (148, 163, 184, 230)
EMBLEM_BG_RGBA = (17, 24, 39, 255)  # #111827
EMBLEM_BORDER_RGBA = (56, 189, 248, 110)

SITE_DISPLAY_URL = "likr.github.io/suite-sparse-catalog"
MAX_OGP_BYTES = 2 * 1024 * 1024
MAX_SNS_BYTES = 4_900_000  # Strictly under 5 MB decimal and 5 MiB binary caps


@dataclass(frozen=True)
class FontSpec:
    sans_bold: list[tuple[str, int]]
    sans_semibold: list[tuple[str, int]]
    sans_medium: list[tuple[str, int]]
    mono_regular: list[tuple[str, int]]
    mono_bold: list[tuple[str, int]]


DEFAULT_FONT_SPEC = FontSpec(
    sans_bold=[
        ("/System/Library/Fonts/Avenir Next.ttc", 0),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf", 0),
    ],
    sans_semibold=[
        ("/System/Library/Fonts/Avenir Next.ttc", 2),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/ubuntu/Ubuntu-M.ttf", 0),
    ],
    sans_medium=[
        ("/System/Library/Fonts/Avenir Next.ttc", 5),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ("/usr/share/fonts/truetype/ubuntu/Ubuntu-M.ttf", 0),
    ],
    mono_regular=[
        ("/System/Library/Fonts/Menlo.ttc", 0),
        ("/System/Library/Fonts/Courier.ttc", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
    ],
    mono_bold=[
        ("/System/Library/Fonts/Menlo.ttc", 1),
        ("/System/Library/Fonts/Menlo.ttc", 0),
        ("/System/Library/Fonts/Courier.ttc", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
    ],
)


def _load_font(
    candidates: list[tuple[str, int]],
    size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str, index in candidates:
        if os.path.exists(path_str):
            try:
                return ImageFont.truetype(path_str, size=size, index=index)
            except OSError:
                continue
    LOGGER.warning("No candidate TrueType font found; falling back to default font (size=%d)", size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _atomic_save_png(image: Image.Image, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp{path.suffix}")
    try:
        image.save(tmp_path, format="PNG", optimize=True, compress_level=9)
        size_bytes = tmp_path.stat().st_size
        os.replace(tmp_path, path)
        return size_bytes
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def choose_grid_shape(count: int, target_aspect: float) -> tuple[int, int]:
    """Choose a `(cols, rows)` grid near `target_aspect`, preferring exact divisors."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if target_aspect <= 0.0:
        raise ValueError(f"target_aspect must be positive, got {target_aspect}")

    min_ar = target_aspect * 0.72
    max_ar = target_aspect * 1.45
    exact_candidates: list[tuple[float, int, int]] = []

    for cols in range(1, count + 1):
        if count % cols != 0:
            continue
        rows = count // cols
        ar = cols / rows
        if min_ar <= ar <= max_ar:
            score = abs(math.log(ar / target_aspect))
            exact_candidates.append((score, cols, rows))

    if exact_candidates:
        exact_candidates.sort(key=lambda item: (item[0], item[1]))
        _, cols, rows = exact_candidates[0]
        return cols, rows

    cols = max(1, min(count, round(math.sqrt(count * target_aspect))))
    rows = math.ceil(count / cols)
    return cols, rows


def assign_rectangular_grid(
    matrices: list[dict[str, Any]],
    src_grid_cols: int,
    src_grid_rows: int,
    target_cols: int,
    target_rows: int,
) -> list[tuple[int, int]]:
    """Map catalog Grid coordinates onto a `(target_cols, target_rows)` lattice via LAP."""
    k_count = len(matrices)
    if k_count == 0:
        return []
    if target_cols * target_rows < k_count:
        raise ValueError(
            f"Target grid {target_cols}x{target_rows} cannot hold {k_count} matrices"
        )
    if src_grid_cols <= 0 or src_grid_rows <= 0:
        raise ValueError("Source grid dimensions must be positive")

    src_coords = np.array(
        [
            [
                (float(m["grid"]["col"]) + 0.5) / float(src_grid_cols),
                (float(m["grid"]["row"]) + 0.5) / float(src_grid_rows),
            ]
            for m in matrices
        ],
        dtype=np.float64,
    )

    n_cells = target_cols * target_rows
    cell_indices = np.arange(n_cells)
    cell_cols = cell_indices % target_cols
    cell_rows = cell_indices // target_cols
    target_centers = np.stack(
        [
            (cell_cols + 0.5) / float(target_cols),
            (cell_rows + 0.5) / float(target_rows),
        ],
        axis=1,
    )

    diff = src_coords[:, None, :] - target_centers[None, :, :]
    cost = np.sum(diff * diff, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    if len(row_ind) != k_count or not np.array_equal(row_ind, np.arange(k_count)):
        raise RuntimeError("linear_sum_assignment failed to match all matrices")

    assigned = [(int(c % target_cols), int(c // target_cols)) for c in col_ind.tolist()]
    if len(set(assigned)) != k_count:
        raise RuntimeError("Duplicate rectangular grid assignments detected")
    return assigned


def _make_background_rgba(width: int, height: int, header_glow_y: float) -> Image.Image:
    """Create dark `#0b0f17` canvas with subtle cyan ambient glow in header region."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx1 = width * 0.20
    cy1 = header_glow_y
    rx1 = width * 0.34
    ry1 = max(height * 0.26, 1.0)
    d1 = ((xx - cx1) / rx1) ** 2 + ((yy - cy1) / ry1) ** 2

    cx2 = width * 0.80
    cy2 = header_glow_y * 0.85
    rx2 = width * 0.30
    ry2 = max(height * 0.24, 1.0)
    d2 = ((xx - cx2) / rx2) ** 2 + ((yy - cy2) / ry2) ** 2

    glow = 0.085 * np.exp(-1.6 * d1) + 0.055 * np.exp(-1.8 * d2)
    arr = np.empty((height, width, 4), dtype=np.uint8)
    arr[:, :, 0] = np.clip(BG_RGB[0] + glow * (56.0 - BG_RGB[0]), 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(BG_RGB[1] + glow * (189.0 - BG_RGB[1]), 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(BG_RGB[2] + glow * (248.0 - BG_RGB[2]), 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def _draw_emblem(draw: ImageDraw.ImageDraw, x: float, y: float, size: float) -> None:
    """Draw favicon-inspired rounded square emblem at 2x coordinates."""
    radius = size * (6.0 / 32.0)
    draw.rounded_rectangle(
        [x, y, x + size, y + size],
        radius=radius,
        fill=EMBLEM_BG_RGBA,
        outline=EMBLEM_BORDER_RGBA,
        width=max(2, round(size * 0.035)),
    )
    p1 = (x + size * (10.0 / 32.0), y + size * (11.0 / 32.0))
    p2 = (x + size * (22.0 / 32.0), y + size * (10.0 / 32.0))
    p3 = (x + size * (16.0 / 32.0), y + size * (22.0 / 32.0))
    line_w = max(2, round(size * (1.6 / 32.0)))
    draw.line([p1, p2, p3, p1], fill=EMBLEM_STROKE_RGBA, width=line_w, joint="curve")

    for center, r_frac, fill in (
        (p1, 3.1 / 32.0, ACCENT_CYAN_RGBA),
        (p2, 2.6 / 32.0, ACCENT_AMBER_RGBA),
        (p3, 3.1 / 32.0, ACCENT_CYAN_RGBA),
    ):
        r = size * r_frac
        draw.ellipse(
            [center[0] - r, center[1] - r, center[0] + r, center[1] + r],
            fill=fill,
        )


def _draw_stat_pills(
    draw: ImageDraw.ImageDraw,
    right_x: float,
    top_y: float,
    pills: list[tuple[str, str]],
    *,
    num_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    label_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pill_height: float,
    pill_pad_x: float,
    pill_gap: float,
    inner_gap: float,
    stroke_w: int,
) -> float:
    """Right-align stat pills ending at `right_x` and return bottom y."""
    measured: list[tuple[str, str, float, float, float]] = []
    for num_text, label_text in pills:
        nb = draw.textbbox((0, 0), num_text, font=num_font)
        lb = draw.textbbox((0, 0), label_text, font=label_font)
        nw = float(nb[2] - nb[0])
        lw = float(lb[2] - lb[0])
        pw = pill_pad_x * 2.0 + nw + inner_gap + lw
        measured.append((num_text, label_text, nw, lw, pw))

    total_w = sum(item[4] for item in measured) + pill_gap * max(0, len(measured) - 1)
    cursor_x = right_x - total_w
    mid_y = top_y + pill_height * 0.5

    for num_text, label_text, nw, _lw, pw in measured:
        draw.rounded_rectangle(
            [cursor_x, top_y, cursor_x + pw, top_y + pill_height],
            radius=pill_height * 0.5,
            fill=PILL_FILL_RGBA,
            outline=PILL_BORDER_RGBA,
            width=stroke_w,
        )
        tx = cursor_x + pill_pad_x
        draw.text((tx, mid_y), num_text, font=num_font, fill=ACCENT_CYAN_RGBA, anchor="lm")
        draw.text(
            (tx + nw + inner_gap, mid_y),
            label_text,
            font=label_font,
            fill=TEXT_SECONDARY_RGBA,
            anchor="lm",
        )
        cursor_x += pw + pill_gap

    return top_y + pill_height


def _paste_grid_tiles(
    canvas: Image.Image,
    matrices: list[dict[str, Any]],
    assignments: list[tuple[int, int]],
    thumbs_dir: Path,
    *,
    x0: int,
    y0: int,
    tile_px: int,
    gap_px: int,
    border_px: int,
) -> None:
    """Paste single-pass LANCZOS thumbnails with crisp tile borders onto `canvas`."""
    draw = ImageDraw.Draw(canvas)
    step = tile_px + gap_px
    for matrix, (col, row) in zip(matrices, assignments, strict=True):
        thumb_path = thumbs_dir / f"{matrix['slug']}.webp"
        if not thumb_path.is_file():
            raise FileNotFoundError(f"Thumbnail not found: {thumb_path}")
        px = x0 + col * step
        py = y0 + row * step
        with Image.open(thumb_path) as raw_thumb:
            rgb_thumb = raw_thumb.convert("RGB")
            if rgb_thumb.size != (tile_px, tile_px):
                tile = rgb_thumb.resize((tile_px, tile_px), Image.Resampling.LANCZOS)
            else:
                tile = rgb_thumb
        canvas.paste(tile, (px, py))
        if border_px > 0:
            draw.rectangle(
                [px, py, px + tile_px - 1, py + tile_px - 1],
                outline=TILE_BORDER_RGB,
                width=border_px,
            )


def render_ogp_image(
    matrices: list[dict[str, Any]],
    summary: dict[str, Any],
    assignments: list[tuple[int, int]],
    grid_cols: int,
    grid_rows: int,
    thumbs_dir: Path,
    font_spec: FontSpec = DEFAULT_FONT_SPEC,
) -> Image.Image:
    """Render 1200x630 OGP card featuring the similarity grid and clean header."""
    width, height = 1200, 630
    ss = 2
    y0 = 152
    avail_w = width - 32
    avail_h = height - y0 - 20
    gap_px = 2 if grid_cols <= 40 else 1
    tile_px = min(
        (avail_w - (grid_cols - 1) * gap_px) // grid_cols,
        (avail_h - (grid_rows - 1) * gap_px) // grid_rows,
    )
    if tile_px < 4:
        gap_px = 0
        tile_px = min(avail_w // grid_cols, avail_h // grid_rows)
    tile_px = max(1, tile_px)
    border_px = 0 if tile_px <= 16 or gap_px == 0 else 1
    grid_w = grid_cols * tile_px + (grid_cols - 1) * gap_px
    grid_h = grid_rows * tile_px + (grid_rows - 1) * gap_px
    x0 = (width - grid_w) // 2
    if grid_w > width - 16 or y0 + grid_h > height - 16:
        raise ValueError(
            f"OGP grid {grid_cols}x{grid_rows} ({grid_w}x{grid_h}) overflows 1200x630 frame"
        )

    chrome = _make_background_rgba(width * ss, height * ss, header_glow_y=72.0 * ss)
    draw = ImageDraw.Draw(chrome)

    pad_x = x0 * ss
    emblem_size = 44 * ss
    emblem_y = 32 * ss
    _draw_emblem(draw, pad_x, emblem_y, emblem_size)

    title_font = _load_font(font_spec.sans_bold, 33 * ss)
    sub_font = _load_font(font_spec.sans_medium, 15 * ss)
    pill_num_font = _load_font(font_spec.mono_bold, 14 * ss)
    pill_lbl_font = _load_font(font_spec.sans_semibold, 13 * ss)
    url_font = _load_font(font_spec.mono_regular, 13 * ss)

    text_x = pad_x + emblem_size + 14 * ss
    draw.text(
        (text_x, 32 * ss),
        "SuiteSparse Visual Catalog",
        font=title_font,
        fill=TEXT_PRIMARY_RGBA,
        anchor="lt",
    )
    rendered_count = int(summary.get("renderedCount", len(matrices)))
    groups_count = int(summary.get("groupsCount", len({m["group"] for m in matrices})))
    kinds_count = int(summary.get("kindsCount", len({m["kind"] for m in matrices})))
    draw.text(
        (text_x, 75 * ss),
        f"{rendered_count} Sparse Matrices (≤100M Edges) · Similarity Grid",
        font=sub_font,
        fill=TEXT_MUTED_RGBA,
        anchor="lt",
    )

    pills = [
        (f"{rendered_count}", "Matrices"),
        (f"{groups_count}", "Groups"),
        (f"{kinds_count}", "Kinds"),
    ]
    right_x = (width - x0) * ss
    pill_bottom = _draw_stat_pills(
        draw,
        right_x=right_x,
        top_y=36 * ss,
        pills=pills,
        num_font=pill_num_font,
        label_font=pill_lbl_font,
        pill_height=30 * ss,
        pill_pad_x=11 * ss,
        pill_gap=8 * ss,
        inner_gap=5 * ss,
        stroke_w=ss,
    )
    draw.text(
        (right_x, pill_bottom + 15 * ss),
        SITE_DISPLAY_URL,
        font=url_font,
        fill=ACCENT_CYAN_RGBA,
        anchor="rt",
    )

    draw.line(
        [(pad_x, 128 * ss), (right_x, 128 * ss)],
        fill=DIVIDER_RGBA,
        width=ss,
    )

    base = chrome.resize((width, height), Image.Resampling.LANCZOS).convert("RGB")
    _paste_grid_tiles(
        base,
        matrices,
        assignments,
        thumbs_dir,
        x0=x0,
        y0=y0,
        tile_px=tile_px,
        gap_px=gap_px,
        border_px=border_px,
    )
    return base


def render_showcase_image(
    matrices: list[dict[str, Any]],
    summary: dict[str, Any],
    assignments: list[tuple[int, int]],
    grid_cols: int,
    grid_rows: int,
    thumbs_dir: Path,
    *,
    width: int = 2400,
    height: int = 1800,
    font_spec: FontSpec = DEFAULT_FONT_SPEC,
) -> Image.Image:
    """Render 4:3 high-resolution showcase image centered on the similarity grid."""
    scale = width / 2400.0
    ss = 2
    gap_px = 1 if grid_cols >= 40 else max(2, round(4 * scale))
    pad_x = round(36 * scale)
    header_h = round(146 * scale)
    footer_h = round(56 * scale)

    avail_w = width - 2 * pad_x
    avail_h = height - header_h - footer_h
    tile_px = min(
        (avail_w - (grid_cols - 1) * gap_px) // grid_cols,
        (avail_h - (grid_rows - 1) * gap_px) // grid_rows,
    )
    if tile_px < 4:
        gap_px = 0
        tile_px = min(avail_w // grid_cols, avail_h // grid_rows)
    tile_px = max(1, tile_px)
    border_px = 0 if tile_px <= 16 or gap_px == 0 else 1
    grid_w = grid_cols * tile_px + (grid_cols - 1) * gap_px
    grid_h = grid_rows * tile_px + (grid_rows - 1) * gap_px
    x0 = (width - grid_w) // 2
    y0 = header_h + max(0, (avail_h - grid_h) // 2)

    chrome = _make_background_rgba(width * ss, height * ss, header_glow_y=72.0 * scale * ss)
    draw = ImageDraw.Draw(chrome)

    side_s = x0 * ss
    right_s = (width - x0) * ss
    emblem_size = round(56 * scale) * ss
    emblem_y = round(32 * scale) * ss
    _draw_emblem(draw, side_s, emblem_y, emblem_size)

    title_font = _load_font(font_spec.sans_bold, max(12, round(46 * scale * ss)))
    sub_font = _load_font(font_spec.sans_medium, max(10, round(21 * scale * ss)))
    pill_num_font = _load_font(font_spec.mono_bold, max(10, round(20 * scale * ss)))
    pill_lbl_font = _load_font(font_spec.sans_semibold, max(10, round(19 * scale * ss)))
    url_font = _load_font(font_spec.mono_regular, max(10, round(19 * scale * ss)))
    footer_font = _load_font(font_spec.mono_regular, max(10, round(17 * scale * ss)))

    text_x = side_s + emblem_size + round(18 * scale) * ss
    draw.text(
        (text_x, round(30 * scale) * ss),
        "SuiteSparse Visual Catalog",
        font=title_font,
        fill=TEXT_PRIMARY_RGBA,
        anchor="lt",
    )
    rendered_count = int(summary.get("renderedCount", len(matrices)))
    groups_count = int(summary.get("groupsCount", len({m["group"] for m in matrices})))
    kinds_count = int(summary.get("kindsCount", len({m["kind"] for m in matrices})))
    draw.text(
        (text_x, round(86 * scale) * ss),
        f"All {rendered_count} Matrices (≤100M Edges) · Visual Similarity Grid",
        font=sub_font,
        fill=TEXT_MUTED_RGBA,
        anchor="lt",
    )

    pills = [
        (f"{rendered_count}", "Matrices"),
        (f"{groups_count}", "Groups"),
        (f"{kinds_count}", "Kinds"),
    ]
    pill_bottom = _draw_stat_pills(
        draw,
        right_x=right_s,
        top_y=round(34 * scale) * ss,
        pills=pills,
        num_font=pill_num_font,
        label_font=pill_lbl_font,
        pill_height=round(40 * scale) * ss,
        pill_pad_x=round(16 * scale) * ss,
        pill_gap=round(12 * scale) * ss,
        inner_gap=round(7 * scale) * ss,
        stroke_w=max(1, round(1.2 * scale * ss)),
    )
    draw.text(
        (right_s, pill_bottom + round(16 * scale) * ss),
        SITE_DISPLAY_URL,
        font=url_font,
        fill=ACCENT_CYAN_RGBA,
        anchor="rt",
    )

    div_y = round(132 * scale) * ss
    draw.line([(side_s, div_y), (right_s, div_y)], fill=DIVIDER_RGBA, width=ss)

    footer_y = ((y0 + grid_h + height) // 2) * ss
    method_str = str(summary.get("method", "")).lower()
    layout_label = (
        "DegTether & Multilevel (Metal)"
        if "multilevel" in method_str
        else "DegTether Cauchy (Metal)"
    )
    draw.text(
        (side_s, footer_y),
        f"{layout_label} · DINOv2 ViT-S/14 + UMAP Similarity Grid",
        font=footer_font,
        fill=TEXT_FOOTER_RGBA,
        anchor="lm",
    )
    draw.text(
        (right_s, footer_y),
        "Interactive Map / Grid / Cards · 2048px Viewer",
        font=footer_font,
        fill=TEXT_FOOTER_RGBA,
        anchor="rm",
    )

    base = chrome.resize((width, height), Image.Resampling.LANCZOS).convert("RGB")
    _paste_grid_tiles(
        base,
        matrices,
        assignments,
        thumbs_dir,
        x0=x0,
        y0=y0,
        tile_px=tile_px,
        gap_px=gap_px,
        border_px=border_px,
    )
    return base


def render_pure_grid_image(
    matrices: list[dict[str, Any]],
    assignments: list[tuple[int, int]],
    grid_cols: int,
    grid_rows: int,
    thumbs_dir: Path,
    *,
    width: int = 2400,
    height: int = 1656,
) -> Image.Image:
    """Render text-free gallery wall of all matrices in the similarity grid."""
    scale = width / 2400.0
    gap_px = 1 if grid_cols >= 40 else max(2, round(4 * scale))
    pad = max(8, round(14 * scale))
    avail_w = width - 2 * pad
    avail_h = height - 2 * pad
    tile_px = min(
        (avail_w - (grid_cols - 1) * gap_px) // grid_cols,
        (avail_h - (grid_rows - 1) * gap_px) // grid_rows,
    )
    if tile_px < 4:
        gap_px = 0
        tile_px = min(avail_w // grid_cols, avail_h // grid_rows)
    tile_px = max(1, tile_px)
    border_px = 0 if tile_px <= 16 or gap_px == 0 else 1
    grid_w = grid_cols * tile_px + (grid_cols - 1) * gap_px
    grid_h = grid_rows * tile_px + (grid_rows - 1) * gap_px
    x0 = (width - grid_w) // 2
    y0 = (height - grid_h) // 2

    canvas = Image.new("RGB", (width, height), BG_RGB)
    _paste_grid_tiles(
        canvas,
        matrices,
        assignments,
        thumbs_dir,
        x0=x0,
        y0=y0,
        tile_px=tile_px,
        gap_px=gap_px,
        border_px=border_px,
    )
    return canvas


def build_social_assets(
    repo_root: Path = REPO_ROOT,
    *,
    catalog_path: Path | None = None,
    thumbs_dir: Path | None = None,
    ogp_out: Path | None = None,
    showcase_out: Path | None = None,
    pure_out: Path | None = None,
) -> dict[str, Any]:
    """Generate `ogp.png`, `sns_grid_showcase.png`, and `sns_grid_pure.png`."""
    catalog_path = catalog_path or repo_root / "web" / "public" / "data" / "catalog.json"
    thumbs_dir = thumbs_dir or repo_root / "web" / "public" / "images" / "thumbs"
    ogp_out = ogp_out or repo_root / "web" / "public" / "images" / "ogp.png"
    showcase_out = showcase_out or repo_root / "social" / "sns_grid_showcase.png"
    pure_out = pure_out or repo_root / "social" / "sns_grid_pure.png"

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    matrices = catalog["matrices"]
    summary = catalog["summary"]
    src_grid = catalog["grid"]
    src_cols = int(src_grid["cols"])
    src_rows = int(src_grid["rows"])

    ogp_cols, ogp_rows = choose_grid_shape(len(matrices), target_aspect=2.65)
    ogp_assign = assign_rectangular_grid(matrices, src_cols, src_rows, ogp_cols, ogp_rows)
    ogp_img = render_ogp_image(
        matrices, summary, ogp_assign, ogp_cols, ogp_rows, thumbs_dir
    )
    ogp_bytes = _atomic_save_png(ogp_img, ogp_out)
    if ogp_bytes > MAX_OGP_BYTES:
        LOGGER.warning("OGP image size %d bytes exceeds %d bytes", ogp_bytes, MAX_OGP_BYTES)

    sns_cols, sns_rows = choose_grid_shape(len(matrices), target_aspect=1.45)
    sns_assign = assign_rectangular_grid(matrices, src_cols, src_rows, sns_cols, sns_rows)

    showcase_dims = [
        (2400, 1800),
        (2000, 1500),
        (1800, 1350),
        (1600, 1200),
        (1400, 1050),
        (1200, 900),
    ]
    showcase_size = (0, 0)
    showcase_bytes = 0
    for w, h in showcase_dims:
        img = render_showcase_image(
            matrices,
            summary,
            sns_assign,
            sns_cols,
            sns_rows,
            thumbs_dir,
            width=w,
            height=h,
        )
        showcase_bytes = _atomic_save_png(img, showcase_out)
        showcase_size = (w, h)
        if showcase_bytes <= MAX_SNS_BYTES:
            break
        LOGGER.info(
            "Showcase %dx%d PNG is %.2f MB (> %.2f MB); trying smaller resolution",
            w,
            h,
            showcase_bytes / (1024 * 1024),
            MAX_SNS_BYTES / (1024 * 1024),
        )
    if showcase_bytes > MAX_SNS_BYTES:
        raise RuntimeError(
            f"Showcase PNG size {showcase_bytes} bytes exceeds MAX_SNS_BYTES={MAX_SNS_BYTES} "
            f"at minimum resolution {showcase_size}"
        )

    pure_dims = [
        (2400, 1656),
        (2000, 1380),
        (1800, 1242),
        (1600, 1104),
        (1400, 966),
        (1200, 828),
    ]
    pure_size = (0, 0)
    pure_bytes = 0
    for w, h in pure_dims:
        img = render_pure_grid_image(
            matrices,
            sns_assign,
            sns_cols,
            sns_rows,
            thumbs_dir,
            width=w,
            height=h,
        )
        pure_bytes = _atomic_save_png(img, pure_out)
        pure_size = (w, h)
        if pure_bytes <= MAX_SNS_BYTES:
            break
        LOGGER.info(
            "Pure grid %dx%d PNG is %.2f MB (> %.2f MB); trying smaller resolution",
            w,
            h,
            pure_bytes / (1024 * 1024),
            MAX_SNS_BYTES / (1024 * 1024),
        )
    if pure_bytes > MAX_SNS_BYTES:
        raise RuntimeError(
            f"Pure grid PNG size {pure_bytes} bytes exceeds MAX_SNS_BYTES={MAX_SNS_BYTES} "
            f"at minimum resolution {pure_size}"
        )

    result = {
        "ogp": {
            "path": str(ogp_out),
            "size": ogp_img.size,
            "bytes": ogp_bytes,
            "grid": (ogp_cols, ogp_rows),
        },
        "showcase": {
            "path": str(showcase_out),
            "size": showcase_size,
            "bytes": showcase_bytes,
            "grid": (sns_cols, sns_rows),
        },
        "pure": {
            "path": str(pure_out),
            "size": pure_size,
            "bytes": pure_bytes,
            "grid": (sns_cols, sns_rows),
        },
    }
    LOGGER.info("Generated social assets: %s", json.dumps(result))
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate OGP and SNS grid visuals from catalog.json."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument("--thumbs-dir", type=Path, default=None)
    parser.add_argument("--ogp-out", type=Path, default=None)
    parser.add_argument("--showcase-out", type=Path, default=None)
    parser.add_argument("--pure-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    build_social_assets(
        repo_root=args.repo_root.resolve(),
        catalog_path=args.catalog,
        thumbs_dir=args.thumbs_dir,
        ogp_out=args.ogp_out,
        showcase_out=args.showcase_out,
        pure_out=args.pure_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
