import { SpriteAtlas } from "./atlas.ts";
import { formatCompact, formatInteger, formatMatrixProperties, formatZoomPercent } from "./state.ts";
import type { CatalogData, CatalogMatrix } from "./types.ts";

export interface CanvasMapOptions {
  canvas: HTMLCanvasElement;
  hoverPreviewEl: HTMLElement;
  hoverThumbCanvas: HTMLCanvasElement;
  hoverIdEl: HTMLElement;
  hoverKindEl: HTMLElement;
  hoverStatsEl: HTMLElement;
  hoverPropsEl: HTMLElement;
  zoomReadoutEl: HTMLElement;
  zoomInBtn: HTMLButtonElement;
  zoomOutBtn: HTMLButtonElement;
  zoomResetBtn: HTMLButtonElement;
  emptyEl: HTMLElement;
  isModalOpen: () => boolean;
  onSelectMatrix: (matrix: CatalogMatrix) => void;
  onInteract?: () => void;
}

interface LayoutBounds {
  cx: number;
  cy: number;
  spanX: number;
  spanY: number;
}

interface TileNode {
  matrix: CatalogMatrix;
  umapX: number;
  umapY: number;
  gridX: number;
  gridY: number;
  matched: boolean;
}

interface CameraAnimation {
  startTime: number;
  duration: number;
  fromZoom: number;
  toZoom: number;
  fromPanX: number;
  toPanX: number;
  fromPanY: number;
  toPanY: number;
}

interface LocatePulse {
  matrixId: string;
  startTime: number;
  duration: number;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 24;
const ZOOM_BUTTON_FACTOR = 1.35;
const MORPH_DURATION_MS = 600;
const PULSE_DURATION_MS = 1800;

function prefersReducedMotion(): boolean {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function easeInOutCubic(t: number): number {
  const x = Math.max(0, Math.min(1, t));
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export class CanvasMap {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly hoverPreviewEl: HTMLElement;
  private readonly hoverThumbCtx: CanvasRenderingContext2D;
  private readonly hoverIdEl: HTMLElement;
  private readonly hoverKindEl: HTMLElement;
  private readonly hoverStatsEl: HTMLElement;
  private readonly hoverPropsEl: HTMLElement;
  private readonly zoomReadoutEl: HTMLElement;
  private readonly zoomInBtn: HTMLButtonElement;
  private readonly zoomOutBtn: HTMLButtonElement;
  private readonly zoomResetBtn: HTMLButtonElement;
  private readonly emptyEl: HTMLElement;
  private readonly isModalOpen: () => boolean;
  private readonly onSelectMatrix: (matrix: CatalogMatrix) => void;
  private readonly onInteract?: () => void;

  private atlas: SpriteAtlas | null = null;
  private nodes: TileNode[] = [];
  private nodeById = new Map<string, TileNode>();
  private umapTileWorldSize = 0.04;
  private gridTileWorldSize = 0.04;
  private mapBounds: LayoutBounds = { cx: 0.5, cy: 0.5, spanX: 1, spanY: 1 };
  private gridBounds: LayoutBounds = { cx: 0.5, cy: 0.5, spanX: 1, spanY: 1 };

  private cssWidth = 800;
  private cssHeight = 600;
  private dpr = 1;
  private active = true;

  private zoom = 1;
  private panX = 0;
  private panY = 0;

  private currentMode: "map" | "grid" = "map";
  private blend = 0; // 0 = Similarity Map, 1 = Grid
  private morphFrom = 0;
  private morphTo = 0;
  private morphStartTime = 0;
  private morphActive = false;

  private camAnim: CameraAnimation | null = null;
  private pulse: LocatePulse | null = null;
  private pulseTimeoutId: number | null = null;

  private hoveredId: string | null = null;
  private lastPreviewId: string | null = null;
  private pointerScreenX = 0;
  private pointerScreenY = 0;

  private activePointers = new Map<number, { x: number; y: number }>();
  private dragPointerId: number | null = null;
  private dragStartX = 0;
  private dragStartY = 0;
  private dragLastX = 0;
  private dragLastY = 0;
  private dragDistance = 0;
  private pinchLastDist = 0;
  private pendingClick: { x: number; y: number } | null = null;
  private readonly handleWindowBlur = (): void => {
    this.resetPointerState();
  };
  private readonly handleViewportResize = (): void => {
    this.updateCanvasSize();
  };

  private rafId: number | null = null;
  private resizeObserver: ResizeObserver;

  constructor(options: CanvasMapOptions) {
    this.canvas = options.canvas;
    const ctx = this.canvas.getContext("2d", { alpha: false });
    if (!ctx) {
      throw new Error("2D canvas context is unavailable");
    }
    this.ctx = ctx;

    this.hoverPreviewEl = options.hoverPreviewEl;
    const thumbCtx = options.hoverThumbCanvas.getContext("2d");
    if (!thumbCtx) {
      throw new Error("Hover preview 2D context is unavailable");
    }
    this.hoverThumbCtx = thumbCtx;
    this.hoverIdEl = options.hoverIdEl;
    this.hoverKindEl = options.hoverKindEl;
    this.hoverStatsEl = options.hoverStatsEl;
    this.hoverPropsEl = options.hoverPropsEl;
    this.zoomReadoutEl = options.zoomReadoutEl;
    this.zoomInBtn = options.zoomInBtn;
    this.zoomOutBtn = options.zoomOutBtn;
    this.zoomResetBtn = options.zoomResetBtn;
    this.emptyEl = options.emptyEl;
    this.isModalOpen = options.isModalOpen;
    this.onSelectMatrix = options.onSelectMatrix;
    this.onInteract = options.onInteract;

    this.canvas.style.touchAction = "none";

    this.resizeObserver = new ResizeObserver(() => this.updateCanvasSize());
    this.resizeObserver.observe(this.canvas.parentElement ?? this.canvas);
    this.updateCanvasSize();
    this.updateZoomControls();
    this.bindEvents();
  }

  setData(catalog: CatalogData, atlas: SpriteAtlas): void {
    this.atlas = atlas;
    const gridCols = Math.max(1, catalog.grid.cols);
    const gridRows = Math.max(1, catalog.grid.rows);
    const k = Math.max(1, catalog.matrices.length);

    this.umapTileWorldSize = Math.min(0.052, 0.72 / Math.sqrt(k));
    this.gridTileWorldSize = Math.min(1 / gridCols, 1 / gridRows) * 0.88;

    this.nodes = catalog.matrices.map((matrix) => ({
      matrix,
      umapX: matrix.umap.x,
      umapY: matrix.umap.y,
      gridX: (matrix.grid.col + 0.5) / gridCols,
      gridY: (matrix.grid.row + 0.5) / gridRows,
      matched: true,
    }));

    this.nodeById.clear();
    for (const node of this.nodes) {
      this.nodeById.set(node.matrix.id, node);
    }

    this.computeLayoutBounds();
    this.updateCanvasSize();
    this.updateZoomControls();
    this.requestRender();
  }

  setMatchedIds(matchedIds: ReadonlySet<string>): void {
    let matchCount = 0;
    for (const node of this.nodes) {
      node.matched = matchedIds.has(node.matrix.id);
      if (node.matched) matchCount += 1;
    }
    this.emptyEl.hidden = this.nodes.length === 0 || matchCount > 0;
    if (this.hoveredId) {
      const hovered = this.nodeById.get(this.hoveredId);
      if (!hovered || !hovered.matched) {
        this.clearHover();
      }
    }
    this.requestRender();
  }

  setActive(active: boolean): void {
    this.active = active;
    if (active) {
      this.updateCanvasSize();
      this.requestRender();
    } else {
      this.clearHover();
      this.resetPointerState();
    }
  }

  setLayoutMode(mode: "map" | "grid", animate = true): void {
    const modeChanged = mode !== this.currentMode;
    this.currentMode = mode;
    const target = mode === "grid" ? 1 : 0;

    if (
      modeChanged &&
      (this.camAnim !== null ||
        Math.abs(this.zoom - 1) >= 1e-3 ||
        Math.abs(this.panX) >= 0.5 ||
        Math.abs(this.panY) >= 0.5)
    ) {
      this.resetCamera(animate);
    }

    if (!animate || prefersReducedMotion()) {
      this.blend = target;
      this.morphFrom = target;
      this.morphTo = target;
      this.morphActive = false;
      this.requestRender();
      return;
    }
    if (Math.abs(this.morphTo - target) < 1e-6 && (this.morphActive || Math.abs(this.blend - target) < 1e-6)) {
      return;
    }
    this.morphFrom = this.blend;
    this.morphTo = target;
    this.morphStartTime = performance.now();
    this.morphActive = true;
    this.requestRender();
  }

  resetCamera(animate = true): void {
    this.clearHover();
    if (!animate || prefersReducedMotion()) {
      this.camAnim = null;
      this.zoom = 1;
      this.panX = 0;
      this.panY = 0;
      this.updateZoomControls();
      this.requestRender();
      return;
    }
    this.animateCameraTo(1, 0, 0, MORPH_DURATION_MS);
  }

  locateMatrix(id: string): void {
    const node = this.nodeById.get(id);
    if (!node) return;

    this.setLayoutMode("map", true);
    const targetZoom = clamp(
      Math.max(this.zoom, Math.min(12, Math.sqrt(this.nodes.length) * 0.22)),
      MIN_ZOOM,
      MAX_ZOOM,
    );
    const base = this.getBaseScale(0);
    const targetPanX = -(node.umapX - this.mapBounds.cx) * base * targetZoom;
    const targetPanY = -(node.umapY - this.mapBounds.cy) * base * targetZoom;

    if (prefersReducedMotion()) {
      this.camAnim = null;
      this.zoom = targetZoom;
      this.panX = targetPanX;
      this.panY = targetPanY;
      this.updateZoomControls();
    } else {
      this.animateCameraTo(targetZoom, targetPanX, targetPanY, MORPH_DURATION_MS);
    }
    if (this.pulseTimeoutId !== null) {
      window.clearTimeout(this.pulseTimeoutId);
      this.pulseTimeoutId = null;
    }
    this.pulse = {
      matrixId: id,
      startTime: performance.now(),
      duration: PULSE_DURATION_MS,
    };
    if (prefersReducedMotion()) {
      this.pulseTimeoutId = window.setTimeout(() => {
        this.pulseTimeoutId = null;
        this.pulse = null;
        this.requestRender();
      }, PULSE_DURATION_MS);
    }
    this.requestRender();
  }

  destroy(): void {
    this.resizeObserver.disconnect();
    window.removeEventListener("blur", this.handleWindowBlur);
    window.removeEventListener("resize", this.handleViewportResize);
    window.visualViewport?.removeEventListener("resize", this.handleViewportResize);
    if (this.pulseTimeoutId !== null) {
      window.clearTimeout(this.pulseTimeoutId);
      this.pulseTimeoutId = null;
    }
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private computeLayoutBounds(): void {
    if (this.nodes.length === 0) {
      this.mapBounds = { cx: 0.5, cy: 0.5, spanX: 1, spanY: 1 };
      this.gridBounds = { cx: 0.5, cy: 0.5, spanX: 1, spanY: 1 };
      return;
    }

    let minMapX = Infinity;
    let maxMapX = -Infinity;
    let minMapY = Infinity;
    let maxMapY = -Infinity;
    let minGridX = Infinity;
    let maxGridX = -Infinity;
    let minGridY = Infinity;
    let maxGridY = -Infinity;

    const halfMap = this.umapTileWorldSize * 0.5;
    const halfGrid = this.gridTileWorldSize * 0.5;

    for (const node of this.nodes) {
      minMapX = Math.min(minMapX, node.umapX - halfMap);
      maxMapX = Math.max(maxMapX, node.umapX + halfMap);
      minMapY = Math.min(minMapY, node.umapY - halfMap);
      maxMapY = Math.max(maxMapY, node.umapY + halfMap);

      minGridX = Math.min(minGridX, node.gridX - halfGrid);
      maxGridX = Math.max(maxGridX, node.gridX + halfGrid);
      minGridY = Math.min(minGridY, node.gridY - halfGrid);
      maxGridY = Math.max(maxGridY, node.gridY + halfGrid);
    }

    this.mapBounds = {
      cx: (minMapX + maxMapX) * 0.5,
      cy: (minMapY + maxMapY) * 0.5,
      spanX: Math.max(this.umapTileWorldSize * 2, maxMapX - minMapX),
      spanY: Math.max(this.umapTileWorldSize * 2, maxMapY - minMapY),
    };

    this.gridBounds = {
      cx: (minGridX + maxGridX) * 0.5,
      cy: (minGridY + maxGridY) * 0.5,
      spanX: Math.max(this.gridTileWorldSize * 2, maxGridX - minGridX),
      spanY: Math.max(this.gridTileWorldSize * 2, maxGridY - minGridY),
    };
  }

  private getViewportFrame(): {
    originX: number;
    originY: number;
    availW: number;
    availH: number;
  } {
    const padX = clamp(this.cssWidth * 0.035, 10, 28);
    const padTop = clamp(this.cssHeight * 0.03, 10, 24);
    const hudReserve = this.cssHeight < 420 ? 48 : this.cssWidth <= 640 ? 48 : 52;
    const availW = Math.max(80, this.cssWidth - padX * 2);
    const availH = Math.max(80, this.cssHeight - padTop - hudReserve);
    return {
      originX: this.cssWidth * 0.5,
      originY: padTop + availH * 0.5,
      availW,
      availH,
    };
  }

  private getBlendedBounds(blend = this.blend): LayoutBounds {
    return {
      cx: this.mapBounds.cx * (1 - blend) + this.gridBounds.cx * blend,
      cy: this.mapBounds.cy * (1 - blend) + this.gridBounds.cy * blend,
      spanX: this.mapBounds.spanX * (1 - blend) + this.gridBounds.spanX * blend,
      spanY: this.mapBounds.spanY * (1 - blend) + this.gridBounds.spanY * blend,
    };
  }

  private resetPointerState(): void {
    this.activePointers.clear();
    this.dragPointerId = null;
    this.dragDistance = 0;
    this.pinchLastDist = 0;
    this.pendingClick = null;
  }

  private animateCameraTo(toZoom: number, toPanX: number, toPanY: number, duration: number): void {
    this.camAnim = {
      startTime: performance.now(),
      duration,
      fromZoom: this.zoom,
      toZoom,
      fromPanX: this.panX,
      toPanX,
      fromPanY: this.panY,
      toPanY,
    };
    this.updateZoomControls();
    this.requestRender();
  }

  private getBaseScale(blend = this.blend): number {
    const { availW, availH } = this.getViewportFrame();
    const bounds = this.getBlendedBounds(blend);
    return Math.max(80, Math.min(availW / bounds.spanX, availH / bounds.spanY));
  }

  private worldToScreen(wx: number, wy: number): { sx: number; sy: number } {
    const { originX, originY } = this.getViewportFrame();
    const bounds = this.getBlendedBounds();
    const scale = this.getBaseScale() * this.zoom;
    return {
      sx: originX + (wx - bounds.cx) * scale + this.panX,
      sy: originY + (wy - bounds.cy) * scale + this.panY,
    };
  }

  private screenToWorld(sx: number, sy: number): { wx: number; wy: number } {
    const { originX, originY } = this.getViewportFrame();
    const bounds = this.getBlendedBounds();
    const scale = this.getBaseScale() * this.zoom;
    return {
      wx: bounds.cx + (sx - originX - this.panX) / scale,
      wy: bounds.cy + (sy - originY - this.panY) / scale,
    };
  }

  private zoomBy(factor: number): void {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return;
    const { originX, originY } = this.getViewportFrame();
    this.zoomAt(rect.left + originX, rect.top + originY, factor);
  }

  private zoomAt(clientX: number, clientY: number, factor: number): void {
    const rect = this.canvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const cy = clientY - rect.top;
    const nextZoom = clamp(this.zoom * factor, MIN_ZOOM, MAX_ZOOM);
    if (Math.abs(nextZoom - this.zoom) < 1e-6) return;

    const { wx, wy } = this.screenToWorld(cx, cy);
    this.zoom = nextZoom;
    const { originX, originY } = this.getViewportFrame();
    const bounds = this.getBlendedBounds();
    const scale = this.getBaseScale() * this.zoom;
    this.panX = cx - originX - (wx - bounds.cx) * scale;
    this.panY = cy - originY - (wy - bounds.cy) * scale;
    this.camAnim = null;
    this.updateZoomControls();
    this.requestRender();
  }

  private updateZoomControls(): void {
    this.zoomReadoutEl.textContent = formatZoomPercent(this.zoom);
    const atMin = this.zoom <= MIN_ZOOM + 1e-3;
    const atMax = this.zoom >= MAX_ZOOM - 1e-3;
    const atDefault =
      !this.camAnim &&
      Math.abs(this.zoom - 1) < 1e-3 &&
      Math.abs(this.panX) < 0.5 &&
      Math.abs(this.panY) < 0.5;
    this.zoomOutBtn.setAttribute("aria-disabled", atMin ? "true" : "false");
    this.zoomInBtn.setAttribute("aria-disabled", atMax ? "true" : "false");
    this.zoomResetBtn.setAttribute("aria-disabled", atDefault ? "true" : "false");
  }

  private updateCanvasSize(): void {
    const target = this.canvas.parentElement ?? this.canvas;
    const rect = target.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) {
      return;
    }
    const width = Math.max(1, Math.round(rect.width));
    const height = Math.max(1, Math.round(rect.height));
    const dpr = Math.max(1, window.devicePixelRatio || 1);

    this.cssWidth = width;
    this.cssHeight = height;
    this.dpr = dpr;

    const pixelW = Math.max(1, Math.round(width * dpr));
    const pixelH = Math.max(1, Math.round(height * dpr));
    if (this.canvas.width !== pixelW || this.canvas.height !== pixelH) {
      this.canvas.width = pixelW;
      this.canvas.height = pixelH;
    }
    this.requestRender();
  }

  private bindEvents(): void {
    window.addEventListener("blur", this.handleWindowBlur);
    window.addEventListener("resize", this.handleViewportResize);
    window.visualViewport?.addEventListener("resize", this.handleViewportResize);

    this.zoomInBtn.addEventListener("click", () => {
      if (this.zoomInBtn.getAttribute("aria-disabled") === "true") return;
      this.onInteract?.();
      this.zoomBy(ZOOM_BUTTON_FACTOR);
    });
    this.zoomOutBtn.addEventListener("click", () => {
      if (this.zoomOutBtn.getAttribute("aria-disabled") === "true") return;
      this.onInteract?.();
      this.zoomBy(1 / ZOOM_BUTTON_FACTOR);
    });
    this.zoomResetBtn.addEventListener("click", () => {
      if (this.zoomResetBtn.getAttribute("aria-disabled") === "true") return;
      this.onInteract?.();
      this.resetCamera(true);
    });

    this.canvas.addEventListener("pointerdown", (e) => {
      if (!this.active || this.isModalOpen() || e.button !== 0) return;
      this.onInteract?.();
      if (e.pointerType === "touch") {
        this.clearHover();
      }
      this.pendingClick = null;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic or already-ended pointers that cannot be captured.
      }
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      this.activePointers.set(e.pointerId, { x, y });
      if (this.camAnim !== null) {
        this.camAnim = null;
        this.updateZoomControls();
      }

      if (this.activePointers.size === 1) {
        this.dragPointerId = e.pointerId;
        this.dragStartX = x;
        this.dragStartY = y;
        this.dragLastX = x;
        this.dragLastY = y;
        this.dragDistance = 0;
      } else if (this.activePointers.size === 2) {
        this.dragPointerId = null;
        this.pinchLastDist = this.computePinchDistance();
      } else {
        this.dragPointerId = null;
      }
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.active || this.isModalOpen()) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      this.pointerScreenX = x;
      this.pointerScreenY = y;

      if (
        e.pointerType === "mouse" &&
        this.activePointers.has(e.pointerId) &&
        (e.buttons & 1) === 0
      ) {
        this.activePointers.delete(e.pointerId);
        if (this.dragPointerId === e.pointerId) {
          this.dragPointerId = null;
        }
        if (this.activePointers.size < 2) {
          this.pinchLastDist = 0;
        }
        this.pendingClick = null;
      }

      if (this.activePointers.has(e.pointerId)) {
        this.activePointers.set(e.pointerId, { x, y });
      }

      if (this.activePointers.size === 2) {
        const pts = Array.from(this.activePointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this.pinchLastDist > 0 && dist > 0) {
          const midClientX = rect.left + (pts[0].x + pts[1].x) * 0.5;
          const midClientY = rect.top + (pts[0].y + pts[1].y) * 0.5;
          this.zoomAt(midClientX, midClientY, dist / this.pinchLastDist);
        }
        this.pinchLastDist = dist;
        return;
      }

      if (this.dragPointerId === e.pointerId) {
        const dx = x - this.dragLastX;
        const dy = y - this.dragLastY;
        this.panX += dx;
        this.panY += dy;
        this.dragLastX = x;
        this.dragLastY = y;
        this.dragDistance = Math.max(
          this.dragDistance,
          Math.hypot(x - this.dragStartX, y - this.dragStartY),
        );
        if (this.dragDistance > 4) {
          this.clearHover();
        }
        this.updateZoomControls();
        this.requestRender();
        return;
      }

      if (e.pointerType !== "touch" && this.activePointers.size === 0) {
        this.updateHoverAt(x, y);
      }
    });

    const handlePointerUpOrCancel = (e: PointerEvent, isCancel: boolean) => {
      if (!this.activePointers.has(e.pointerId)) {
        return;
      }

      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;

      if (this.dragPointerId === e.pointerId) {
        this.dragDistance = Math.max(
          this.dragDistance,
          Math.hypot(x - this.dragStartX, y - this.dragStartY),
        );
      }

      const insideCanvas = x >= 0 && x <= rect.width && y >= 0 && y <= rect.height;
      const wasSingleClick =
        !isCancel &&
        !this.isModalOpen() &&
        insideCanvas &&
        this.dragPointerId === e.pointerId &&
        this.activePointers.size === 1 &&
        this.dragDistance < 6 &&
        e.button === 0;

      this.activePointers.delete(e.pointerId);
      if (this.dragPointerId === e.pointerId) {
        this.dragPointerId = null;
      }
      if (this.activePointers.size < 2) {
        this.pinchLastDist = 0;
      }

      // Defer dialog.showModal() to the click event so it does not collide with
      // native <dialog closedby="any"> light-dismiss running after pointerup.
      this.pendingClick = wasSingleClick ? { x, y } : null;
    };

    this.canvas.addEventListener("pointerup", (e) => handlePointerUpOrCancel(e, false));
    this.canvas.addEventListener("pointercancel", (e) => handlePointerUpOrCancel(e, true));
    this.canvas.addEventListener("lostpointercapture", (e) => {
      if (e.pointerType === "mouse" && (e.buttons & 1) !== 0) return;
      handlePointerUpOrCancel(e, true);
    });
    this.canvas.addEventListener("contextmenu", () => {
      this.resetPointerState();
    });
    this.canvas.addEventListener("click", (e) => {
      const clickPos = this.pendingClick;
      this.pendingClick = null;
      if (!this.active || !clickPos || this.isModalOpen() || e.button !== 0) return;

      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (Math.hypot(x - clickPos.x, y - clickPos.y) > 16) return;

      const hit = this.hitTest(clickPos.x, clickPos.y);
      if (hit) {
        this.clearHover();
        this.onSelectMatrix(hit.matrix);
      }
    });
    this.canvas.addEventListener("pointerleave", () => {
      if (this.dragPointerId === null) {
        this.clearHover();
      }
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.active) return;
        e.preventDefault();
        const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 120 : e.deltaY;
        const factor = Math.exp(-delta * 0.0018);
        this.zoomAt(e.clientX, e.clientY, factor);
      },
      { passive: false },
    );

    this.canvas.addEventListener("keydown", (e) => {
      if (!this.active || this.isModalOpen() || e.ctrlKey || e.metaKey || e.altKey) return;
      const activeEl = document.activeElement;
      if (activeEl instanceof HTMLElement) {
        const tag = activeEl.tagName;
        if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || activeEl.closest("dialog")) {
          return;
        }
      }

      const step = e.shiftKey ? 120 : 48;

      switch (e.key) {
        case "ArrowLeft":
        case "a":
        case "A":
          e.preventDefault();
          this.panX += step;
          this.camAnim = null;
          this.updateZoomControls();
          this.requestRender();
          break;
        case "ArrowRight":
        case "d":
        case "D":
          e.preventDefault();
          this.panX -= step;
          this.camAnim = null;
          this.updateZoomControls();
          this.requestRender();
          break;
        case "ArrowUp":
        case "w":
        case "W":
          e.preventDefault();
          this.panY += step;
          this.camAnim = null;
          this.updateZoomControls();
          this.requestRender();
          break;
        case "ArrowDown":
        case "s":
        case "S":
          e.preventDefault();
          this.panY -= step;
          this.camAnim = null;
          this.updateZoomControls();
          this.requestRender();
          break;
        case "+":
        case "=":
          e.preventDefault();
          this.zoomBy(ZOOM_BUTTON_FACTOR);
          break;
        case "-":
        case "_":
          e.preventDefault();
          this.zoomBy(1 / ZOOM_BUTTON_FACTOR);
          break;
        case "0":
        case "r":
        case "R":
          e.preventDefault();
          this.resetCamera(true);
          break;
        case "Enter":
        case " ":
          if (this.hoveredId) {
            e.preventDefault();
            const node = this.nodeById.get(this.hoveredId);
            if (node) {
              this.clearHover();
              this.onSelectMatrix(node.matrix);
            }
          }
          break;
      }
    });
  }

  private computePinchDistance(): number {
    const pts = Array.from(this.activePointers.values());
    if (pts.length < 2) return 0;
    return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  }

  private getNodeGeometry(node: TileNode): { sx: number; sy: number; sizePx: number } {
    const wx = node.umapX * (1 - this.blend) + node.gridX * this.blend;
    const wy = node.umapY * (1 - this.blend) + node.gridY * this.blend;
    const tileWorld =
      this.umapTileWorldSize * (1 - this.blend) + this.gridTileWorldSize * this.blend;
    const { sx, sy } = this.worldToScreen(wx, wy);
    const sizePx = Math.max(4, tileWorld * this.getBaseScale() * this.zoom);
    return { sx, sy, sizePx };
  }

  private hitTest(sx: number, sy: number): TileNode | null {
    for (let i = this.nodes.length - 1; i >= 0; i -= 1) {
      const node = this.nodes[i];
      if (!node.matched) continue;
      const geom = this.getNodeGeometry(node);
      const half = geom.sizePx * 0.5;
      if (
        sx >= geom.sx - half &&
        sx <= geom.sx + half &&
        sy >= geom.sy - half &&
        sy <= geom.sy + half
      ) {
        return node;
      }
    }
    return null;
  }

  private updateHoverAt(sx: number, sy: number): void {
    const hit = this.hitTest(sx, sy);
    const nextId = hit ? hit.matrix.id : null;
    if (nextId !== this.hoveredId) {
      this.hoveredId = nextId;
      this.canvas.style.cursor = nextId ? "pointer" : "grab";
      this.requestRender();
    }
    if (hit) {
      this.showHoverPreview(hit.matrix, sx, sy);
    } else {
      this.hoverPreviewEl.hidden = true;
    }
  }

  clearHover(): void {
    if (this.hoveredId !== null) {
      this.hoveredId = null;
      this.canvas.style.cursor = "grab";
      this.requestRender();
    }
    this.hoverPreviewEl.hidden = true;
  }

  private showHoverPreview(matrix: CatalogMatrix, sx: number, sy: number): void {
    if (this.lastPreviewId !== matrix.id) {
      this.lastPreviewId = matrix.id;
      this.hoverIdEl.textContent = matrix.id;
      this.hoverKindEl.textContent = matrix.kind;
      this.hoverStatsEl.textContent = `${formatInteger(matrix.nrows)} × ${formatInteger(matrix.ncols)} · ${formatCompact(matrix.nnz)} NNZ`;
      this.hoverPropsEl.textContent = formatMatrixProperties(matrix);

      this.hoverThumbCtx.fillStyle = "#0b0f17";
      this.hoverThumbCtx.fillRect(0, 0, 96, 96);
      if (this.atlas) {
        this.atlas.drawTile(this.hoverThumbCtx, matrix.atlasIndex, 0, 0, 96, 96);
      }
    }

    this.hoverPreviewEl.hidden = false;
    const cardW = this.hoverPreviewEl.offsetWidth || 288;
    const cardH = this.hoverPreviewEl.offsetHeight || 122;
    const margin = 16;
    let left = sx + margin;
    let top = sy + margin;
    if (left + cardW > this.cssWidth - 12) {
      left = Math.max(12, sx - cardW - margin);
    }
    const nearZoomControls = left + cardW > this.cssWidth - 224;
    const maxBottom = nearZoomControls ? this.cssHeight - 64 : this.cssHeight - 12;
    if (top + cardH > maxBottom) {
      top = Math.max(12, Math.min(sy - cardH - margin, maxBottom - cardH));
    }
    this.hoverPreviewEl.style.transform = `translate3d(${Math.round(left)}px, ${Math.round(top)}px, 0)`;
  }

  private requestRender(): void {
    if (this.rafId !== null) return;
    this.rafId = requestAnimationFrame((now) => {
      this.rafId = null;
      this.renderFrame(now);
    });
  }

  private renderFrame(now: number): void {
    let keepAnimating = false;

    if (this.morphActive) {
      const elapsed = now - this.morphStartTime;
      const t = clamp(elapsed / MORPH_DURATION_MS, 0, 1);
      const eased = easeInOutCubic(t);
      this.blend = this.morphFrom + (this.morphTo - this.morphFrom) * eased;
      if (t >= 1) {
        this.blend = this.morphTo;
        this.morphActive = false;
      } else {
        keepAnimating = true;
      }
    }

    if (this.camAnim) {
      const elapsed = now - this.camAnim.startTime;
      const t = clamp(elapsed / this.camAnim.duration, 0, 1);
      const eased = easeInOutCubic(t);
      this.zoom = this.camAnim.fromZoom + (this.camAnim.toZoom - this.camAnim.fromZoom) * eased;
      this.panX = this.camAnim.fromPanX + (this.camAnim.toPanX - this.camAnim.fromPanX) * eased;
      this.panY = this.camAnim.fromPanY + (this.camAnim.toPanY - this.camAnim.fromPanY) * eased;
      if (t >= 1) {
        this.camAnim = null;
      } else {
        keepAnimating = true;
      }
      this.updateZoomControls();
    }

    if (this.pulse) {
      if (now - this.pulse.startTime >= this.pulse.duration) {
        this.pulse = null;
      } else if (!prefersReducedMotion()) {
        keepAnimating = true;
      }
    }

    this.draw(now);

    if (this.hoveredId && this.active && !this.hoverPreviewEl.hidden) {
      const hovered = this.nodeById.get(this.hoveredId);
      if (hovered) {
        this.showHoverPreview(hovered.matrix, this.pointerScreenX, this.pointerScreenY);
      }
    }

    if (keepAnimating && this.active) {
      this.requestRender();
    }
  }

  private draw(now: number): void {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // Background matching #0b0f17 so dark matrix tiles blend seamlessly into deep space
    ctx.fillStyle = "#0b0f17";
    ctx.fillRect(0, 0, this.cssWidth, this.cssHeight);

    if (!this.atlas || this.nodes.length === 0) return;

    const hoveredNode = this.hoveredId ? this.nodeById.get(this.hoveredId) ?? null : null;
    const neighborIds = new Set<string>();
    if (hoveredNode) {
      for (const sim of hoveredNode.matrix.topSimilar) {
        neighborIds.add(sim.id);
      }
    }

    const pad = 40;
    // Pass 1: Non-highlighted tiles
    for (const node of this.nodes) {
      if (hoveredNode && (node === hoveredNode || neighborIds.has(node.matrix.id))) {
        continue;
      }
      const { sx, sy, sizePx } = this.getNodeGeometry(node);
      const half = sizePx * 0.5;
      if (
        sx + half < -pad ||
        sx - half > this.cssWidth + pad ||
        sy + half < -pad ||
        sy - half > this.cssHeight + pad
      ) {
        continue;
      }

      const isPulsed = this.pulse !== null && this.pulse.matrixId === node.matrix.id;
      const alpha = isPulsed ? 1 : !node.matched ? 0.12 : hoveredNode ? 0.36 : 0.96;
      this.drawTileBox(ctx, node, sx, sy, sizePx, alpha, "rgba(148, 163, 184, 0.14)", 1);
    }

    // Pass 2: Hover visual-similarity links + neighbor tiles + hovered tile
    if (hoveredNode) {
      const hoveredGeom = this.getNodeGeometry(hoveredNode);
      this.drawSimilarLinks(ctx, hoveredNode, hoveredGeom);

      for (const sim of hoveredNode.matrix.topSimilar) {
        const neighbor = this.nodeById.get(sim.id);
        if (!neighbor) continue;
        const geom = this.getNodeGeometry(neighbor);
        const half = geom.sizePx * 0.5;
        if (
          geom.sx + half >= -pad &&
          geom.sx - half <= this.cssWidth + pad &&
          geom.sy + half >= -pad &&
          geom.sy - half <= this.cssHeight + pad
        ) {
          this.drawTileBox(ctx, neighbor, geom.sx, geom.sy, geom.sizePx, 1, "#f59e0b", 2);
        }
      }

      this.drawTileBox(
        ctx,
        hoveredNode,
        hoveredGeom.sx,
        hoveredGeom.sy,
        hoveredGeom.sizePx * 1.08,
        1,
        "#38bdf8",
        2.5,
      );
    }

    // Pass 3: Locate on Map highlight
    if (this.pulse) {
      const target = this.nodeById.get(this.pulse.matrixId);
      if (target) {
        const geom = this.getNodeGeometry(target);
        ctx.save();
        if (prefersReducedMotion()) {
          ctx.strokeStyle = "rgba(56, 189, 248, 0.95)";
          ctx.lineWidth = 3;
          ctx.strokeRect(
            geom.sx - geom.sizePx * 0.56,
            geom.sy - geom.sizePx * 0.56,
            geom.sizePx * 1.12,
            geom.sizePx * 1.12,
          );
        } else {
          const progress = clamp((now - this.pulse.startTime) / this.pulse.duration, 0, 1);
          const wave = (progress * 3) % 1;
          const fade = 1 - progress;
          const radius = geom.sizePx * 0.65 + wave * 34;

          ctx.strokeStyle = `rgba(56, 189, 248, ${(0.95 * fade * (1 - wave * 0.5)).toFixed(3)})`;
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(geom.sx, geom.sy, radius, 0, Math.PI * 2);
          ctx.stroke();

          ctx.strokeStyle = `rgba(250, 204, 21, ${(0.85 * fade).toFixed(3)})`;
          ctx.lineWidth = 2;
          ctx.strokeRect(
            geom.sx - geom.sizePx * 0.55,
            geom.sy - geom.sizePx * 0.55,
            geom.sizePx * 1.1,
            geom.sizePx * 1.1,
          );
        }
        ctx.restore();
      }
    }
  }

  private drawTileBox(
    ctx: CanvasRenderingContext2D,
    node: TileNode,
    cx: number,
    cy: number,
    sizePx: number,
    alpha: number,
    borderColor: string,
    borderWidth: number,
  ): void {
    if (!this.atlas) return;
    const x = cx - sizePx * 0.5;
    const y = cy - sizePx * 0.5;

    ctx.save();
    ctx.globalAlpha = alpha;
    this.atlas.drawTile(ctx, node.matrix.atlasIndex, x, y, sizePx, sizePx);
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = borderWidth;
    ctx.strokeRect(x, y, sizePx, sizePx);
    ctx.restore();
  }

  private drawSimilarLinks(
    ctx: CanvasRenderingContext2D,
    hoveredNode: TileNode,
    hoveredGeom: { sx: number; sy: number; sizePx: number },
  ): void {
    ctx.save();
    ctx.lineCap = "round";

    hoveredNode.matrix.topSimilar.forEach((sim, idx) => {
      const neighbor = this.nodeById.get(sim.id);
      if (!neighbor) return;
      const targetGeom = this.getNodeGeometry(neighbor);

      const dx = targetGeom.sx - hoveredGeom.sx;
      const dy = targetGeom.sy - hoveredGeom.sy;
      const dist = Math.hypot(dx, dy);
      if (dist < 1) return;

      const nx = -dy / dist;
      const ny = dx / dist;
      const bend = Math.min(48, dist * 0.14) * (idx % 2 === 0 ? 1 : -1);
      const cx = (hoveredGeom.sx + targetGeom.sx) * 0.5 + nx * bend;
      const cy = (hoveredGeom.sy + targetGeom.sy) * 0.5 + ny * bend;

      const strength = clamp((sim.score - 0.5) * 2, 0.35, 1);
      ctx.shadowColor = "rgba(56, 189, 248, 0.65)";
      ctx.shadowBlur = 8;
      ctx.strokeStyle =
        idx < 3
          ? `rgba(56, 189, 248, ${(0.5 + 0.4 * strength).toFixed(2)})`
          : `rgba(245, 158, 11, ${(0.4 + 0.35 * strength).toFixed(2)})`;
      ctx.lineWidth = idx < 3 ? 2.1 : 1.5;

      ctx.beginPath();
      ctx.moveTo(hoveredGeom.sx, hoveredGeom.sy);
      ctx.quadraticCurveTo(cx, cy, targetGeom.sx, targetGeom.sy);
      ctx.stroke();
    });

    ctx.restore();
  }
}
