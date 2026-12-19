#!/usr/bin/env python3
"""Record a crisp 1920x1080 30fps H.264 walkthrough video of SuiteSparse Visual Catalog."""

from __future__ import annotations

import base64
import functools
import http.server
import json
import math
import os
import shutil
import socketserver
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import imageio_ffmpeg
from playwright.sync_api import CDPSession, Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = REPO_ROOT / "web" / "dist"
SOCIAL_DIR = REPO_ROOT / "social"
CATALOG_JSON = WEB_DIST / "data" / "catalog.json"
OUT_MP4 = SOCIAL_DIR / "walkthrough_2849.mp4"
DEFAULT_STILLS_DIR: Path | None = None

CSS_W = 1280
CSS_H = 720
DPR = 1.5  # 1280x720 * 1.5 = 1920x1080 native pixels with readable UI chrome
FPS = 30
DT_MS = 1000.0 / FPS


def _find_chrome() -> str | None:
    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return found
    for path in (
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if Path(path).is_file():
            return path
    return None


def ease_in_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - x) ** 3


def _resolve_within(root: Path, rel: str, *, allow_root: bool = False) -> str:
    root_resolved = root.resolve()
    if not rel or rel.startswith("/") or "\x00" in rel:
        return str(root_resolved / "__wt_not_found__")
    candidate = (root_resolved / rel).resolve()
    if not candidate.is_relative_to(root_resolved):
        return str(root_resolved / "__wt_not_found__")
    if not allow_root and candidate == root_resolved:
        return str(root_resolved / "__wt_not_found__")
    return str(candidate)


class CatalogHTTPHandler(http.server.SimpleHTTPRequestHandler):
    """Serve web/dist under /suite-sparse-catalog/ and social assets under /__wt_assets/."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".webp": "image/webp",
            ".js": "application/javascript",
            ".mjs": "application/javascript",
            ".css": "text/css",
            ".json": "application/json",
            ".png": "image/png",
            ".svg": "image/svg+xml",
        }
        super().__init__(*args, **kwargs)

    def translate_path(self, path: str) -> str:
        clean = urllib.parse.unquote(path.split("?", 1)[0].split("#", 1)[0])
        if clean.startswith("/__wt_assets/"):
            rel = clean[len("/__wt_assets/") :]
            return _resolve_within(SOCIAL_DIR, rel)
        prefix = "/suite-sparse-catalog/"
        if clean == "/suite-sparse-catalog":
            return str(WEB_DIST / "index.html")
        if clean.startswith(prefix):
            rel = clean[len(prefix) :]
            if not rel:
                return str(WEB_DIST / "index.html")
            return _resolve_within(WEB_DIST, rel, allow_root=True)
        rel = clean.lstrip("/")
        if not rel:
            return str(WEB_DIST / "index.html")
        return _resolve_within(WEB_DIST, rel, allow_root=True)

    def log_message(self, format: str, *args: Any) -> None:
        return


class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_server() -> tuple[ThreadedTCPServer, int]:
    handler = functools.partial(CatalogHTTPHandler, directory=str(WEB_DIST))
    server = ThreadedTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


VCLOCK_INIT_JS = r"""
(() => {
  const realNow = performance.now.bind(performance);
  const realRAF = window.requestAnimationFrame.bind(window);
  const realCAF = window.cancelAnimationFrame.bind(window);

  let frozen = false;
  let virtualNow = 0;
  let nextId = 1;
  let queue = new Map();
  const realIdMap = new Map();

  Object.defineProperty(performance, "now", {
    configurable: true,
    value: () => (frozen ? virtualNow : realNow()),
  });

  window.requestAnimationFrame = (cb) => {
    if (!frozen) {
      const id = nextId++;
      const rid = realRAF((ts) => {
        realIdMap.delete(id);
        cb(frozen ? virtualNow : ts);
      });
      realIdMap.set(id, rid);
      return id;
    }
    const id = nextId++;
    queue.set(id, cb);
    return id;
  };

  window.cancelAnimationFrame = (id) => {
    if (realIdMap.has(id)) {
      realCAF(realIdMap.get(id));
      realIdMap.delete(id);
    }
    queue.delete(id);
  };

  window.__vclock = {
    freeze() {
      if (frozen) return;
      virtualNow = realNow();
      frozen = true;
      for (const [, rid] of realIdMap.entries()) {
        realCAF(rid);
      }
      realIdMap.clear();
    },
    step(dtMs) {
      if (!frozen) {
        this.freeze();
      }
      virtualNow += dtMs;
      const batch = Array.from(queue.entries());
      queue.clear();
      for (const [, cb] of batch) {
        try {
          cb(virtualNow);
        } catch (err) {
          console.error("vclock raf callback error:", err);
        }
      }
      return virtualNow;
    },
    now() {
      return frozen ? virtualNow : realNow();
    },
  };
})();
"""

OVERLAY_CSS = r"""
#__wt-overlay {
  position: fixed;
  inset: 0;
  width: 100vw;
  height: 100vh;
  margin: 0;
  padding: 0;
  border: 0;
  background: transparent;
  z-index: 99999;
  pointer-events: none;
  font-family: "Ubuntu", "Liberation Sans", system-ui, sans-serif;
  overflow: hidden;
  user-select: none;
}
#__wt-overlay::backdrop {
  display: none;
}

#__wt-scrim {
  position: fixed;
  inset: 0;
  background: #0b0f17;
  opacity: 0;
  pointer-events: none;
}

/* Intro / Outro full-bleed cards */
#__wt-card-layer {
  position: fixed;
  inset: 0;
  display: none;
  align-items: center;
  justify-content: center;
  opacity: 0;
  background: #0b0f17;
  overflow: hidden;
}

#__wt-card-bg {
  position: absolute;
  inset: -40px;
  background-image: url("/__wt_assets/sns_grid_pure.png");
  background-size: cover;
  background-position: center;
  filter: brightness(0.74) saturate(1.18);
  transform-origin: center center;
  transform: scale(1.06);
}

#__wt-card-vignette {
  position: absolute;
  inset: 0;
  background: radial-gradient(ellipse at center, rgba(11, 15, 23, 0.34) 0%, rgba(11, 15, 23, 0.72) 70%, rgba(11, 15, 23, 0.90) 100%);
}

.wt-card {
  position: relative;
  z-index: 2;
  width: 760px;
  padding: 40px 48px;
  border-radius: 22px;
  background: rgba(15, 23, 38, 0.84);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border: 1px solid rgba(56, 189, 248, 0.34);
  box-shadow: 0 28px 80px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.08);
  text-align: center;
  color: #f8fafc;
}

.wt-emblem-row {
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 14px;
}

.wt-emblem {
  width: 44px;
  height: 44px;
  border-radius: 11px;
  border: 1px solid rgba(56, 189, 248, 0.45);
  box-shadow: 0 0 22px rgba(56, 189, 248, 0.25);
}

.wt-title {
  margin: 0 0 16px;
  font-size: 44px;
  line-height: 1.12;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #f8fafc;
  text-shadow: 0 2px 18px rgba(0, 0, 0, 0.5);
}

.wt-sub {
  margin: 4px 0 0;
  font-size: 18px;
  font-weight: 500;
  color: #cbd5e1;
  letter-spacing: 0.01em;
}

.wt-url-pill {
  display: inline-block;
  padding: 10px 24px;
  border-radius: 999px;
  background: rgba(56, 189, 248, 0.14);
  border: 1px solid rgba(56, 189, 248, 0.58);
  color: #7dd3fc;
  font-size: 20px;
  font-weight: 700;
  font-family: "Liberation Mono", ui-monospace, monospace;
  letter-spacing: -0.01em;
  box-shadow: 0 0 28px rgba(56, 189, 248, 0.18);
}

/* Minimal single-line English corner pill */
#__wt-caption {
  position: fixed;
  left: 16px;
  bottom: 12px;
  padding: 6px 13px;
  border-radius: 999px;
  background: rgba(11, 15, 23, 0.86);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border: 1px solid rgba(56, 189, 248, 0.35);
  box-shadow: 0 8px 22px rgba(0, 0, 0, 0.48);
  color: #f1f5f9;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.01em;
  white-space: nowrap;
  opacity: 0;
  transform: translateY(6px);
}

/* Synthetic pointer cursor */
#__wt-cursor {
  position: fixed;
  left: 0;
  top: 0;
  width: 24px;
  height: 24px;
  margin-left: -12px;
  margin-top: -12px;
  border-radius: 50%;
  border: 2px solid rgba(248, 250, 252, 0.92);
  background: rgba(56, 189, 248, 0.24);
  box-shadow: 0 0 14px rgba(56, 189, 248, 0.65);
  opacity: 0;
  transform: translate(-100px, -100px) scale(1);
}
#__wt-cursor::after {
  content: "";
  position: absolute;
  left: 50%;
  top: 50%;
  width: 5px;
  height: 5px;
  margin-left: -2.5px;
  margin-top: -2.5px;
  border-radius: 50%;
  background: #f8fafc;
}
#__wt-cursor-ring {
  position: fixed;
  left: 0;
  top: 0;
  width: 44px;
  height: 44px;
  margin-left: -22px;
  margin-top: -22px;
  border-radius: 50%;
  border: 2px solid rgba(56, 189, 248, 0.9);
  opacity: 0;
  transform: translate(-100px, -100px) scale(0.4);
}
"""

OVERLAY_HTML = r"""
<div id="__wt-card-layer">
  <div id="__wt-card-bg"></div>
  <div id="__wt-card-vignette"></div>
  <div id="__wt-outro-card" class="wt-card" style="display:block;">
    <div class="wt-emblem-row">
      <svg class="wt-emblem" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
        <rect width="32" height="32" rx="6" fill="#0b0f17"/>
        <circle cx="10" cy="11" r="3" fill="#38bdf8"/>
        <circle cx="22" cy="10" r="2.5" fill="#f59e0b"/>
        <circle cx="16" cy="22" r="3" fill="#38bdf8"/>
        <path d="M10 11 L22 10 L16 22 Z" fill="none" stroke="#94a3b8" stroke-width="1.5"/>
      </svg>
    </div>
    <h1 class="wt-title">SuiteSparse Visual Catalog</h1>
    <p class="wt-sub" style="margin: 0 0 24px;">2,849 Graphs · Up to 64.9M Nodes / 97.7M Edges</p>
    <div class="wt-url-pill">https://likr.github.io/suite-sparse-catalog/</div>
  </div>
</div>

<div id="__wt-caption"></div>

<div id="__wt-scrim"></div>
<div id="__wt-cursor-ring"></div>
<div id="__wt-cursor"></div>
"""


def compute_map_screen_pos(
    matrices: list[dict[str, Any]],
    rect: dict[str, float],
    target_id: str,
) -> tuple[float, float]:
    """Mirror canvas_map.ts bounds & camera projection at zoom=1, pan=0, blend=0."""
    n = len(matrices)
    tile_world = min(0.052, 0.72 / math.sqrt(n))
    half = tile_world * 0.5
    min_x = min(m["umap"]["x"] - half for m in matrices)
    max_x = max(m["umap"]["x"] + half for m in matrices)
    min_y = min(m["umap"]["y"] - half for m in matrices)
    max_y = max(m["umap"]["y"] + half for m in matrices)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    span_x = max(tile_world * 2.0, max_x - min_x)
    span_y = max(tile_world * 2.0, max_y - min_y)

    w = rect["width"]
    h = rect["height"]
    pad_x = max(10.0, min(28.0, w * 0.035))
    pad_top = max(10.0, min(24.0, h * 0.03))
    hud_reserve = 48.0 if (h < 420 or w <= 640) else 52.0
    avail_w = max(80.0, w - pad_x * 2.0)
    avail_h = max(80.0, h - pad_top - hud_reserve)
    origin_x = w * 0.5
    origin_y = pad_top + avail_h * 0.5
    base_scale = max(80.0, min(avail_w / span_x, avail_h / span_y))

    target = next(m for m in matrices if m["id"] == target_id)
    sx = rect["x"] + origin_x + (target["umap"]["x"] - cx) * base_scale
    sy = rect["y"] + origin_y + (target["umap"]["y"] - cy) * base_scale
    return sx, sy


class Recorder:
    def __init__(
        self,
        page: Page,
        cdp: CDPSession,
        ffmpeg_proc: subprocess.Popen[bytes],
        stills_dir: Path | None = None,
    ) -> None:
        self.page = page
        self.cdp = cdp
        self.proc = ffmpeg_proc
        self.stills_dir = stills_dir
        self.frame_idx = 0
        self.chapters: list[tuple[str, int, int]] = []
        self._active_chapter: tuple[str, int] | None = None

    def mark_chapter(self, name: str) -> None:
        if self._active_chapter is not None:
            prev_name, start = self._active_chapter
            self.chapters.append((prev_name, start, self.frame_idx))
        self._active_chapter = (name, self.frame_idx)

    def finalize_chapters(self) -> list[tuple[str, int, int]]:
        if self._active_chapter is not None:
            prev_name, start = self._active_chapter
            self.chapters.append((prev_name, start, self.frame_idx))
            self._active_chapter = None
        return self.chapters

    def capture(self, step_ms: float = DT_MS, still_name: str | None = None) -> None:
        scroll_y = self.page.evaluate(
            f"() => {{ window.__vclock.step({step_ms:.6f}); return window.scrollY || 0; }}"
        )
        res = self.cdp.send(
            "Page.captureScreenshot",
            {
                "format": "png",
                "clip": {"x": 0, "y": float(scroll_y), "width": CSS_W, "height": CSS_H, "scale": DPR},
            },
        )
        raw = base64.b64decode(res["data"])
        assert self.proc.stdin is not None
        self.proc.stdin.write(raw)
        if still_name and self.stills_dir is not None:
            self.stills_dir.mkdir(parents=True, exist_ok=True)
            (self.stills_dir / f"{still_name}.png").write_bytes(raw)
        self.frame_idx += 1
        if self.frame_idx % 120 == 0:
            print(f"  captured {self.frame_idx} frames ({self.frame_idx / FPS:.1f}s)", flush=True)

    def set_caption(
        self,
        text: str,
        opacity: float = 1.0,
        offset_y: float = 0.0,
    ) -> None:
        self.page.evaluate(
            """([text, opacity, offsetY]) => {
              const el = document.getElementById("__wt-caption");
              el.textContent = text;
              el.style.opacity = String(opacity);
              el.style.transform = `translateY(${offsetY}px)`;
            }""",
            [text, opacity, offset_y],
        )

    def hide_caption(self) -> None:
        self.page.evaluate(
            """() => {
              const el = document.getElementById("__wt-caption");
              el.style.opacity = "0";
              el.style.transform = "translateY(6px)";
            }"""
        )

    def set_cursor(self, x: float, y: float, opacity: float = 1.0, scale: float = 1.0) -> None:
        self.page.evaluate(
            """([x, y, opacity, scale]) => {
              const cur = document.getElementById("__wt-cursor");
              cur.style.opacity = String(opacity);
              cur.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
            }""",
            [x, y, opacity, scale],
        )

    def set_cursor_ring(self, x: float, y: float, opacity: float = 0.0, scale: float = 0.4) -> None:
        self.page.evaluate(
            """([x, y, opacity, scale]) => {
              const ring = document.getElementById("__wt-cursor-ring");
              ring.style.opacity = String(opacity);
              ring.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
            }""",
            [x, y, opacity, scale],
        )

    def move_cursor_smooth(
        self,
        from_xy: tuple[float, float],
        to_xy: tuple[float, float],
        frames: int,
        real_mouse: bool = True,
        step_ms: float = DT_MS,
        end_opacity: float = 1.0,
    ) -> None:
        x0, y0 = from_xy
        x1, y1 = to_xy
        for i in range(1, frames + 1):
            t = ease_in_out_cubic(i / frames)
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            op = 1.0 + (end_opacity - 1.0) * t
            if real_mouse:
                self.page.mouse.move(x, y)
            self.set_cursor(x, y, op, 1.0)
            self.capture(step_ms=step_ms)

    def pulse_click(self, x: float, y: float, frames: int = 6) -> None:
        for i in range(frames):
            t = i / max(1, frames - 1)
            self.set_cursor(x, y, 1.0, 1.0 - 0.18 * math.sin(t * math.pi))
            self.set_cursor_ring(x, y, opacity=(1.0 - t) * 0.95, scale=0.45 + t * 0.95)
            self.capture()
        self.set_cursor_ring(x, y, 0.0, 0.4)


def wait_for_hover_id(page: Page, timeout_s: float = 0.45) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        text = page.locator("#hover-preview-id").text_content() or ""
        hidden = page.locator("#hover-preview").is_hidden()
        if not hidden and text:
            time.sleep(0.14)
            return text
        time.sleep(0.025)
    time.sleep(0.12)
    return page.locator("#hover-preview-id").text_content() or ""


def wait_for_full_modal_image(page: Page, timeout_s: float = 15.0) -> None:
    page.wait_for_function(
        """() => {
          const dlg = document.getElementById("detail-dialog");
          const img = document.getElementById("detail-full-img");
          const loading = document.getElementById("viewer-loading");
          return dlg && dlg.open && img && !img.hidden && img.complete && img.naturalWidth > 0 && loading && loading.hidden;
        }""",
        polling=50,
        timeout=timeout_s * 1000,
    )
    time.sleep(0.25)


def wait_for_visible_card_thumbs(page: Page, timeout_s: float = 15.0) -> None:
    page.wait_for_function(
        """() => {
          const imgs = Array.from(document.querySelectorAll("#cards-grid img.card-thumb")).slice(0, 12);
          return imgs.length >= 6 && imgs.every((im) => im.complete && im.naturalWidth > 0);
        }""",
        polling=50,
        timeout=timeout_s * 1000,
    )
    time.sleep(0.15)


def build_video(stills_dir: Path | None = DEFAULT_STILLS_DIR) -> None:
    if not (WEB_DIST / "index.html").is_file() or not CATALOG_JSON.is_file():
        raise FileNotFoundError(
            f"Built web assets not found at {WEB_DIST}. Run `npm --prefix web run build` first."
        )
    chrome_path = _find_chrome()
    if chrome_path is None:
        raise FileNotFoundError("Chrome/Chromium executable not found.")

    catalog_data = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    matrices = catalog_data["matrices"]
    server, port = start_server()
    base_url = f"http://127.0.0.1:{port}/suite-sparse-catalog/"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_mp4 = SOCIAL_DIR / ".walkthrough_2849.tmp.mp4"

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level",
        "4.1",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp_mp4),
    ]
    ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    atlas_loaded: set[str] = set()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=chrome_path,
                args=[
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu-sandbox",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            context = browser.new_context(
                viewport={"width": CSS_W, "height": CSS_H},
                device_scale_factor=DPR,
                color_scheme="dark",
            )
            page = context.new_page()
            page.on(
                "response",
                lambda resp: atlas_loaded.add(Path(resp.url.split("?")[0]).name)
                if resp.ok and "atlas_" in resp.url
                else None,
            )
            page.add_init_script(VCLOCK_INIT_JS)
            print(f"Loading {base_url} ...", flush=True)
            page.goto(base_url, wait_until="networkidle")
            page.wait_for_function(
                '() => document.getElementById("count-indicator")?.textContent?.includes("2849")',
                timeout=20000,
            )
            # Trigger and wait for atlas_64.webp & atlas_128.webp upgrade for crisp tiles
            canvas_box = page.locator("#map-canvas").bounding_box()
            assert canvas_box is not None
            page.mouse.move(
                canvas_box["x"] + canvas_box["width"] * 0.5,
                canvas_box["y"] + canvas_box["height"] * 0.5,
            )
            for _ in range(4):
                page.mouse.wheel(0, -600)
                time.sleep(0.08)
            t0 = time.monotonic()
            while "atlas_128.webp" not in atlas_loaded and time.monotonic() - t0 < 15.0:
                time.sleep(0.1)
            page.locator("#map-zoom-reset").click()
            time.sleep(1.0)
            print(f"Loaded atlases: {sorted(atlas_loaded)}", flush=True)

            page.evaluate(
                """() => new Promise(async (resolve) => {
                  await document.fonts.ready;
                  requestAnimationFrame(() => requestAnimationFrame(resolve));
                })"""
            )
            # Mount overlay inside manual popover top layer so it renders above <dialog>.showModal()
            page.evaluate(
                """([css, html]) => {
                  const style = document.createElement("style");
                  style.textContent = css;
                  document.head.appendChild(style);
                  const root = document.createElement("div");
                  root.id = "__wt-overlay";
                  root.setAttribute("popover", "manual");
                  root.innerHTML = html;
                  document.body.appendChild(root);
                  window.__wtRaiseOverlay = () => {
                    try {
                      if (root.matches(":popover-open")) root.hidePopover();
                      root.showPopover();
                    } catch (_) {}
                  };
                  window.__wtRaiseOverlay();
                }""",
                [OVERLAY_CSS, OVERLAY_HTML],
            )
            page.evaluate("() => window.__vclock.freeze()")
            page.evaluate(
                """() => new Promise((resolve) => {
                  const img = new Image();
                  img.onload = () => resolve(true);
                  img.onerror = () => resolve(false);
                  img.src = "/__wt_assets/sns_grid_pure.png";
                })"""
            )

            cdp = context.new_cdp_session(page)
            rec = Recorder(page, cdp, ffmpeg_proc, stills_dir=stills_dir)

            # -----------------------------------------------------------------
            # SCENE 1: MAP VIEW & TOP-8 SIMILARITY LINKS
            # -----------------------------------------------------------------
            rec.mark_chapter("Map")
            print("Scene 1: Map view & hover Top-8 similarity links", flush=True)
            canvas_box = page.locator("#map-canvas").bounding_box()
            assert canvas_box is not None

            rec.set_caption("Similarity Map", opacity=1.0, offset_y=0.0)
            for i in range(18):
                rec.capture(still_name="01_map_overview" if i == 6 else None)

            road_xy = compute_map_screen_pos(matrices, canvas_box, "DIMACS10/road_usa")
            mawi_xy = compute_map_screen_pos(matrices, canvas_box, "MAWI/mawi_201512020030")
            start_xy = (
                canvas_box["x"] + canvas_box["width"] * 0.50,
                canvas_box["y"] + canvas_box["height"] * 0.45,
            )
            rec.set_cursor(*start_xy, 0.0, 1.0)
            rec.move_cursor_smooth(start_xy, road_xy, frames=22)
            hovered_1 = wait_for_hover_id(page)
            print(f"  Scene 1 hover #1 (target DIMACS10/road_usa): {hovered_1}", flush=True)
            for i in range(30):
                rec.capture(still_name="02_map_hover_road" if i == 12 else None)

            rec.move_cursor_smooth(road_xy, mawi_xy, frames=22)
            hovered_2 = wait_for_hover_id(page)
            print(f"  Scene 1 hover #2 (target MAWI/mawi_201512020030): {hovered_2}", flush=True)
            for i in range(28):
                rec.capture(still_name="03_map_hover_mawi" if i == 12 else None)

            # -----------------------------------------------------------------
            # SCENE 2: SMOOTH ZOOM & CACHED PAN
            # -----------------------------------------------------------------
            rec.mark_chapter("ZoomPan")
            print("Scene 2: Smooth zoom & pan in Map view", flush=True)
            rec.set_caption("Zoom & Pan", opacity=1.0)
            cluster_xy = compute_map_screen_pos(matrices, canvas_box, "Hardesty/Hardesty3")
            rec.move_cursor_smooth(mawi_xy, cluster_xy, frames=18)
            for i in range(28):
                page.mouse.move(*cluster_xy)
                page.mouse.wheel(0, -36)
                rec.set_cursor(*cluster_xy, 0.85, 1.0)
                rec.capture(still_name="04_map_zoomed_cluster" if i == 26 else None)
            print(f"  Scene 2 zoom readout: {page.locator('#zoom-readout').text_content()}", flush=True)

            drag_start = (
                canvas_box["x"] + canvas_box["width"] * 0.56,
                canvas_box["y"] + canvas_box["height"] * 0.44,
            )
            rec.move_cursor_smooth(cluster_xy, drag_start, frames=10)
            page.mouse.move(*drag_start)
            page.mouse.down()
            drag_end = (drag_start[0] - 180, drag_start[1] + 55)
            for i in range(1, 31):
                t = ease_in_out_cubic(i / 30.0)
                nx = drag_start[0] + (drag_end[0] - drag_start[0]) * t
                ny = drag_start[1] + (drag_end[1] - drag_start[1]) * t
                page.mouse.move(nx, ny)
                rec.set_cursor(nx, ny, 0.9, 0.92)
                rec.capture()
            page.mouse.up()
            rec.set_cursor(*drag_end, 0.9, 1.0)
            for _ in range(6):
                rec.capture()

            hover_pt = (
                canvas_box["x"] + canvas_box["width"] * 0.50,
                canvas_box["y"] + canvas_box["height"] * 0.46,
            )
            rec.move_cursor_smooth(drag_end, hover_pt, frames=12)
            hovered_3 = wait_for_hover_id(page)
            print(f"  Scene 2 zoomed hover: {hovered_3}", flush=True)
            for i in range(24):
                rec.capture(still_name="05_map_zoomed_hover" if i == 10 else None)

            # -----------------------------------------------------------------
            # SCENE 3: MORPH MAP -> GRID & ZOOMED COMPARISON
            # -----------------------------------------------------------------
            rec.mark_chapter("Grid")
            print("Scene 3: Map -> Grid animated morph", flush=True)
            reset_box = page.locator("#map-zoom-reset").bounding_box()
            grid_tab_box = page.locator("#tab-grid").bounding_box()
            assert reset_box is not None and grid_tab_box is not None
            reset_xy = (
                reset_box["x"] + reset_box["width"] * 0.5,
                reset_box["y"] + reset_box["height"] * 0.5,
            )
            grid_tab_xy = (
                grid_tab_box["x"] + grid_tab_box["width"] * 0.5,
                grid_tab_box["y"] + grid_tab_box["height"] * 0.5,
            )

            rec.move_cursor_smooth(hover_pt, reset_xy, frames=12)
            page.mouse.click(*reset_xy)
            for _ in range(18):
                rec.capture()

            rec.move_cursor_smooth(reset_xy, grid_tab_xy, frames=12)
            rec.pulse_click(*grid_tab_xy, frames=6)
            page.locator("#tab-grid").click()
            rec.set_caption("Map → Grid", opacity=1.0)
            rec.set_cursor(*grid_tab_xy, 0.0, 1.0)
            for i in range(38):
                rec.capture(step_ms=16.6667, still_name="06_grid_morph_mid" if i == 18 else None)
            for i in range(20):
                rec.capture(still_name="07_grid_full" if i == 10 else None)

            grid_focus_xy = (
                canvas_box["x"] + canvas_box["width"] * 0.68,
                canvas_box["y"] + canvas_box["height"] * 0.72,
            )
            rec.move_cursor_smooth(grid_tab_xy, grid_focus_xy, frames=10)
            for i in range(26):
                page.mouse.move(*grid_focus_xy)
                page.mouse.wheel(0, -42)
                rec.set_cursor(*grid_focus_xy, 0.7, 1.0)
                rec.capture()
            print(f"  Scene 3 grid zoom readout: {page.locator('#zoom-readout').text_content()}", flush=True)
            rec.set_cursor(*grid_focus_xy, 0.0, 1.0)
            for i in range(20):
                rec.capture(still_name="08_grid_zoomed" if i == 10 else None)

            # -----------------------------------------------------------------
            # SCENE 4: CARDS VIEW, SORT & BIPARTITE FILTER
            # -----------------------------------------------------------------
            rec.mark_chapter("Cards")
            print("Scene 4: Cards view, sort & bipartite filter", flush=True)
            cards_tab_box = page.locator("#tab-cards").bounding_box()
            assert cards_tab_box is not None
            cards_tab_xy = (
                cards_tab_box["x"] + cards_tab_box["width"] * 0.5,
                cards_tab_box["y"] + cards_tab_box["height"] * 0.5,
            )
            rec.move_cursor_smooth(grid_focus_xy, cards_tab_xy, frames=12)
            rec.pulse_click(*cards_tab_xy, frames=6)
            page.locator("#tab-cards").click()
            wait_for_visible_card_thumbs(page)
            rec.set_caption("Cards · Bipartite Filter", opacity=1.0)
            rec.set_cursor(*cards_tab_xy, 0.0, 1.0)
            for _ in range(12):
                rec.capture()

            sort_box = page.locator("#sort-select").bounding_box()
            assert sort_box is not None
            sort_xy = (
                sort_box["x"] + sort_box["width"] * 0.5,
                sort_box["y"] + sort_box["height"] * 0.5,
            )
            rec.move_cursor_smooth(cards_tab_xy, sort_xy, frames=10)
            page.locator("#sort-select").select_option("nnz-desc")
            wait_for_visible_card_thumbs(page)
            park_xy = (sort_xy[0] + 40, sort_xy[1] + 38)
            rec.move_cursor_smooth(sort_xy, park_xy, frames=8, real_mouse=False, end_opacity=0.0)
            for i in range(22):
                rec.capture(still_name="09_cards_nnz_desc" if i == 10 else None)

            search_box = page.locator("#search-input").bounding_box()
            assert search_box is not None
            search_xy = (
                search_box["x"] + search_box["width"] * 0.72,
                search_box["y"] + search_box["height"] * 0.5,
            )
            rec.move_cursor_smooth(park_xy, search_xy, frames=10)
            page.locator("#search-input").focus()
            word = "bipartite"
            for idx_ch in range(1, len(word) + 1):
                page.locator("#search-input").fill(word[:idx_ch])
                for _ in range(3):
                    rec.capture()
            wait_for_visible_card_thumbs(page)
            print(f"  Scene 4 cards count (bipartite): {page.locator('#count-indicator').text_content()}", flush=True)
            rec.set_cursor(*search_xy, 0.0, 1.0)
            for i in range(18):
                rec.capture(still_name="10_cards_bipartite" if i == 8 else None)

            for i in range(1, 21):
                y = ease_in_out_cubic(i / 20.0) * 280.0
                page.evaluate(f"window.scrollTo({{ top: {y:.1f}, behavior: 'instant' }})")
                rec.capture()
            for _ in range(6):
                rec.capture()

            # -----------------------------------------------------------------
            # SCENE 5a: 2048px FULL VIEWER — VLSI/vas_stokes_4M
            # -----------------------------------------------------------------
            rec.mark_chapter("DetailStokes")
            print("Scene 5a: 2048px detail viewer (VLSI/vas_stokes_4M)", flush=True)
            for i in range(6):
                op = (i + 1) / 6.0
                page.evaluate(f'document.getElementById("__wt-scrim").style.opacity = "{op:.3f}"')
                rec.capture()
            # Behind opaque scrim: blur search input and reset Map camera to 100% overview
            # so clicking "Locate on Map" later flies cleanly from 100% instead of leftover grid zoom.
            page.evaluate(
                """() => {
                  if (document.activeElement && document.activeElement.blur) {
                    document.activeElement.blur();
                  }
                  window.scrollTo({ top: 0, behavior: "instant" });
                }"""
            )
            page.locator("#clear-filters-btn").click()
            page.locator("#tab-map").click()
            page.locator("#map-zoom-reset").click()
            page.evaluate("() => { for (let i = 0; i < 45; i++) window.__vclock.step(20); }")
            page.evaluate('window.location.hash = "#view=map&matrix=VLSI/vas_stokes_4M"')
            wait_for_full_modal_image(page)
            page.evaluate("window.__wtRaiseOverlay()")
            rec.set_caption("2048px Detail · 97.7M Edges", opacity=1.0)
            for i in range(6):
                op = 1.0 - (i + 1) / 6.0
                page.evaluate(f'document.getElementById("__wt-scrim").style.opacity = "{op:.3f}"')
                rec.capture()
            for i in range(24):
                rec.capture(still_name="11_modal_stokes_full" if i == 10 else None)

            stage_box = page.locator("#viewer-stage").bounding_box()
            assert stage_box is not None
            stage_cx = stage_box["x"] + stage_box["width"] * 0.5
            stage_cy = stage_box["y"] + stage_box["height"] * 0.46
            rec.move_cursor_smooth((stage_cx + 70, stage_cy + 70), (stage_cx, stage_cy), frames=8)
            for i in range(20):
                page.mouse.move(stage_cx, stage_cy)
                page.mouse.wheel(0, -25)
                rec.set_cursor(stage_cx, stage_cy, 0.0, 1.0)
                rec.capture()
            modal_zoom = page.locator("#viewer-zoom-readout").text_content()
            print(f"  Scene 5a modal zoom readout: {modal_zoom}", flush=True)

            page.mouse.move(stage_cx, stage_cy)
            page.mouse.down()
            pan_frames = 72
            for i in range(1, pan_frames + 1):
                ang = (i / pan_frames) * math.pi * 1.45
                px = stage_cx + math.sin(ang) * 105.0
                py = stage_cy + (1.0 - math.cos(ang)) * 48.0
                page.mouse.move(px, py)
                rec.capture(still_name="12_modal_stokes_zoomed" if i == 24 else None)
            page.mouse.up()
            for _ in range(10):
                rec.capture()

            # -----------------------------------------------------------------
            # SCENE 5b: ULTRA-LARGE OOC — MAWI/mawi_201512020030 & LOCATE ON MAP
            # -----------------------------------------------------------------
            rec.mark_chapter("DetailMawiLocate")
            print("Scene 5b: Ultra-large OOC MAWI/mawi_201512020030 + Locate on Map", flush=True)
            for i in range(6):
                op = (i + 1) / 6.0
                page.evaluate(f'document.getElementById("__wt-scrim").style.opacity = "{op:.3f}"')
                rec.capture()
            page.evaluate('window.location.hash = "#view=map&matrix=MAWI/mawi_201512020030"')
            wait_for_full_modal_image(page)
            page.evaluate("window.__wtRaiseOverlay()")
            rec.set_caption("64.9M Nodes · Locate on Map", opacity=1.0)
            for i in range(6):
                op = 1.0 - (i + 1) / 6.0
                page.evaluate(f'document.getElementById("__wt-scrim").style.opacity = "{op:.3f}"')
                rec.capture()
            for i in range(28):
                rec.capture(still_name="13_modal_mawi_ooc" if i == 12 else None)

            locate_box = page.locator("#detail-locate-btn").bounding_box()
            assert locate_box is not None
            locate_xy = (
                locate_box["x"] + locate_box["width"] * 0.5,
                locate_box["y"] + locate_box["height"] * 0.5,
            )
            rec.move_cursor_smooth((locate_xy[0] - 80, locate_xy[1] + 50), locate_xy, frames=12)
            rec.pulse_click(*locate_xy, frames=6)
            page.locator("#detail-locate-btn").click()
            page.evaluate("() => { if (document.activeElement && document.activeElement.blur) document.activeElement.blur(); }")
            rec.set_cursor(*locate_xy, 0.0, 1.0)
            for i in range(38):
                rec.capture(step_ms=16.0, still_name="14a_locate_flying" if i == 18 else None)
            print(f"  Scene 5b locate zoom readout: {page.locator('#zoom-readout').text_content()}", flush=True)
            for i in range(36):
                rec.capture(step_ms=22.0, still_name="14_locate_mawi_pulse" if i == 12 else None)

            # -----------------------------------------------------------------
            # OUTRO CARD (2.6s = 78 frames)
            # -----------------------------------------------------------------
            rec.mark_chapter("Outro")
            print("Scene 6: Outro card", flush=True)
            rec.hide_caption()
            page.evaluate(
                """() => {
                  const layer = document.getElementById("__wt-card-layer");
                  layer.style.display = "flex";
                  layer.style.opacity = "0";
                  document.getElementById("__wt-outro-card").style.display = "block";
                  document.getElementById("__wt-card-bg").style.transform = "scale(1.04)";
                }"""
            )
            outro_frames = 78
            for i in range(outro_frames):
                t = i / (outro_frames - 1)
                fade = 1.0 if i >= 14 else ease_in_out_cubic((i + 1) / 14.0)
                bg_scale = 1.02 + 0.05 * t
                page.evaluate(
                    """([fade, bgScale]) => {
                      document.getElementById("__wt-card-layer").style.opacity = String(fade.toFixed(3));
                      document.getElementById("__wt-card-bg").style.transform = `scale(${bgScale.toFixed(4)})`;
                    }""",
                    [fade, bg_scale],
                )
                rec.capture(still_name="15_outro" if i == 45 else None)

            chapters = rec.finalize_chapters()
            total_frames = rec.frame_idx
            print(f"Finished capturing {total_frames} frames ({total_frames / FPS:.2f}s).", flush=True)
            print("Chapter timings:", flush=True)
            for cname, s_f, e_f in chapters:
                print(f"  {cname:18s}: {s_f / FPS:5.2f}s - {e_f / FPS:5.2f}s ({e_f - s_f:3d}f)", flush=True)
            context.close()
            browser.close()

        assert ffmpeg_proc.stdin is not None
        ffmpeg_proc.stdin.close()
        stderr = ffmpeg_proc.stderr.read().decode("utf-8", errors="replace") if ffmpeg_proc.stderr else ""
        rc = ffmpeg_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}:\n{stderr[-2000:]}")
        os.replace(tmp_mp4, OUT_MP4)
        size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"SUCCESS: wrote {OUT_MP4} ({OUT_MP4.stat().st_size:,} bytes / {size_mb:.2f} MiB)", flush=True)
    finally:
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        if ffmpeg_proc.poll() is None:
            ffmpeg_proc.kill()
        server.shutdown()


if __name__ == "__main__":
    stills_env = os.environ.get("WT_STILLS_DIR")
    build_video(Path(stills_env) if stills_env else None)
