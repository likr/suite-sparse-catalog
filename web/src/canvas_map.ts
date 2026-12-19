import { SpriteAtlas } from "./atlas.ts";
import {
  assetUrl,
  formatCompact,
  formatInteger,
  formatMatrixProperties,
  formatZoomPercent,
} from "./state.ts";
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
  initialActive?: boolean;
}

interface LayoutBounds {
  cx: number;
  cy: number;
  spanX: number;
  spanY: number;
}

interface SimilarLink {
  node: TileNode;
  score: number;
  index: number;
}

interface TileNode {
  matrix: CatalogMatrix;
  order: number;
  umapX: number;
  umapY: number;
  gridX: number;
  gridY: number;
  gridCol: number;
  gridRow: number;
  atlasCol: number;
  atlasRow: number;
  similarLinks: SimilarLink[];
  matched: boolean;
}

interface CameraState {
  blend: number;
  invBlend: number;
  originX: number;
  originY: number;
  cx: number;
  cy: number;
  scale: number;
  tileWorld: number;
  sizePx: number;
  half: number;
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
const HOVER_THUMB_DEBOUNCE_MS = 60;
const HOVER_THUMB_CACHE_MAX = 32;
const HOVER_DIM_OVERLAY = "rgba(11, 15, 23, 0.62)";
const TILE_BORDER_COLOR = "rgba(148, 163, 184, 0.14)";
const MAX_FULL_CACHE_DIM = 4096;
const MAX_FULL_CACHE_PIXELS = 4_194_304;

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
  private atlasUnsub: (() => void) | null = null;
  private nodes: TileNode[] = [];
  private nodeById = new Map<string, TileNode>();
  private gridCols = 1;
  private gridRows = 1;
  private gridLookup: (TileNode | null)[] = [];
  private umapBucketCols = 1;
  private umapBucketRows = 1;
  private umapBuckets: TileNode[][] = [];
  private umapTileWorldSize = 0.04;
  private gridTileWorldSize = 0.04;
  private mapBounds: LayoutBounds = { cx: 0.5, cy: 0.5, spanX: 1, spanY: 1 };
  private gridBounds: LayoutBounds = { cx: 0.5, cy: 0.5, spanX: 1, spanY: 1 };

  private readonly baseCanvas: HTMLCanvasElement;
  private readonly baseCtx: CanvasRenderingContext2D;
  private baseDirty = true;
  private baseValid = false;
  private baseMode: "full" | "viewport" = "viewport";
  private baseBlend = -1;
  private baseZoom = -1;
  private baseDpr = -1;
  private baseAtlasTileSize = -1;
  private baseAtlasImage: CanvasImageSource | null = null;
  private basePanX = 0;
  private basePanY = 0;
  private baseOriginX = 0;
  private baseOriginY = 0;
  private zoomFrame = false;
  private readonly reducedMotionQuery: MediaQueryList | null;
  private canvasRectLeft = 0;
  private canvasRectTop = 0;
  private canvasRectWidth = 800;
  private canvasRectHeight = 600;
  private canvasRectDirty = true;
  private lastZoomText = "";
  private lastAtMin: boolean | null = null;
  private lastAtMax: boolean | null = null;
  private lastAtDefault: boolean | null = null;
  private readonly matchedVisible: TileNode[] = [];
  private readonly matchedVisibleX: number[] = [];
  private readonly matchedVisibleY: number[] = [];
  private readonly unmatchedVisible: TileNode[] = [];
  private readonly unmatchedVisibleX: number[] = [];
  private readonly unmatchedVisibleY: number[] = [];
  private readonly cam: CameraState = {
    blend: 0,
    invBlend: 1,
    originX: 400,
    originY: 300,
    cx: 0.5,
    cy: 0.5,
    scale: 1,
    tileWorld: 0.04,
    sizePx: 4,
    half: 2,
  };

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
  private previewWidth = 288;
  private previewHeight = 122;
  private hoverThumbTimer: number | null = null;
  private readonly hoverThumbCache = new Map<string, HTMLImageElement>();
  private readonly hoverThumbLoading = new Set<string>();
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
    this.canvasRectDirty = true;
    this.updateCanvasSize();
  };
  private readonly handleScroll = (): void => {
    this.canvasRectDirty = true;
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

    this.baseCanvas = document.createElement("canvas");
    const baseCtx = this.baseCanvas.getContext("2d", { alpha: false });
    if (!baseCtx) {
      throw new Error("Base layer 2D context is unavailable");
    }
    this.baseCtx = baseCtx;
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
    this.active = options.initialActive ?? true;
    this.reducedMotionQuery =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;

    this.canvas.style.touchAction = "none";

    this.resizeObserver = new ResizeObserver(() => this.updateCanvasSize());
    this.resizeObserver.observe(this.canvas.parentElement ?? this.canvas);
    if (this.active) {
      this.updateCanvasSize();
    }
    this.updateZoomControls();
    this.bindEvents();
  }

  setData(catalog: CatalogData, atlas: SpriteAtlas): void {
    this.atlasUnsub?.();
    this.atlas = atlas;
    this.atlasUnsub = atlas.onUpgrade(() => {
      this.baseDirty = true;
      this.baseValid = false;
      this.requestRender();
    });
    const gridCols = Math.max(1, catalog.grid.cols);
    const gridRows = Math.max(1, catalog.grid.rows);
    const atlasCols = Math.max(1, catalog.atlas.cols);
    const k = Math.max(1, catalog.matrices.length);

    this.gridCols = gridCols;
    this.gridRows = gridRows;
    this.umapTileWorldSize = Math.min(0.052, 0.72 / Math.sqrt(k));
    this.gridTileWorldSize = Math.min(1 / gridCols, 1 / gridRows) * 0.88;

    this.nodes = catalog.matrices.map((matrix, order) => ({
      matrix,
      order,
      umapX: matrix.umap.x,
      umapY: matrix.umap.y,
      gridX: (matrix.grid.col + 0.5) / gridCols,
      gridY: (matrix.grid.row + 0.5) / gridRows,
      gridCol: matrix.grid.col,
      gridRow: matrix.grid.row,
      atlasCol: matrix.atlasIndex % atlasCols,
      atlasRow: (matrix.atlasIndex / atlasCols) | 0,
      similarLinks: [],
      matched: true,
    }));

    this.nodeById.clear();
    this.gridLookup = new Array<TileNode | null>(gridCols * gridRows).fill(null);
    for (let i = 0; i < this.nodes.length; i += 1) {
      const node = this.nodes[i];
      this.nodeById.set(node.matrix.id, node);
      if (node.gridCol >= 0 && node.gridCol < gridCols && node.gridRow >= 0 && node.gridRow < gridRows) {
        this.gridLookup[node.gridRow * gridCols + node.gridCol] = node;
      }
    }

    for (let i = 0; i < this.nodes.length; i += 1) {
      const node = this.nodes[i];
      const sims = node.matrix.topSimilar;
      const links: SimilarLink[] = [];
      for (let s = 0; s < sims.length; s += 1) {
        const target = this.nodeById.get(sims[s].id);
        if (target) {
          links.push({ node: target, score: sims[s].score, index: s });
        }
      }
      node.similarLinks = links;
    }

    this.buildUmapSpatialIndex();
    this.computeLayoutBounds();
    this.baseDirty = true;
    this.baseValid = false;
    this.updateZoomControls();
    if (this.active) {
      this.updateCanvasSize();
      this.requestRender();
    }
  }

  private buildUmapSpatialIndex(): void {
    const cellSize = Math.max(0.01, this.umapTileWorldSize);
    const cols = Math.max(1, Math.ceil(1 / cellSize));
    const rows = Math.max(1, Math.ceil(1 / cellSize));
    this.umapBucketCols = cols;
    this.umapBucketRows = rows;
    const buckets: TileNode[][] = new Array(cols * rows);
    for (let i = 0; i < buckets.length; i += 1) {
      buckets[i] = [];
    }
    for (let i = 0; i < this.nodes.length; i += 1) {
      const node = this.nodes[i];
      const bx = clamp((node.umapX * cols) | 0, 0, cols - 1);
      const by = clamp((node.umapY * rows) | 0, 0, rows - 1);
      buckets[by * cols + bx].push(node);
    }
    this.umapBuckets = buckets;
  }

  setMatchedIds(matchedIds: ReadonlySet<string>): void {
    let matchCount = 0;
    let changed = false;
    for (let i = 0; i < this.nodes.length; i += 1) {
      const node = this.nodes[i];
      const matched = matchedIds.has(node.matrix.id);
      if (node.matched !== matched) {
        node.matched = matched;
        changed = true;
      }
      if (matched) matchCount += 1;
    }
    const nextEmptyHidden = this.nodes.length === 0 || matchCount > 0;
    if (this.emptyEl.hidden !== nextEmptyHidden) {
      this.emptyEl.hidden = nextEmptyHidden;
    }
    if (this.hoveredId) {
      const hovered = this.nodeById.get(this.hoveredId);
      if (!hovered || !hovered.matched) {
        this.clearHover();
      }
    }
    if (changed) {
      this.baseDirty = true;
      this.baseValid = false;
      if (this.active) {
        this.requestRender();
      }
    }
  }

  setActive(active: boolean): void {
    this.active = active;
    if (active) {
      this.canvasRectDirty = true;
      this.updateCanvasSize();
      this.requestRender();
    } else {
      if (this.rafId !== null) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
      this.clearHover();
      this.resetPointerState();
    }
  }

  setLayoutMode(mode: "map" | "grid", animate = true): void {
    const modeChanged = mode !== this.currentMode;
    this.currentMode = mode;
    const target = mode === "grid" ? 1 : 0;

    if (modeChanged) {
      this.clearHover();
    }

    if (
      modeChanged &&
      (this.camAnim !== null ||
        Math.abs(this.zoom - 1) >= 1e-3 ||
        Math.abs(this.panX) >= 0.5 ||
        Math.abs(this.panY) >= 0.5)
    ) {
      this.resetCamera(animate);
    }

    if (!animate || this.prefersReducedMotion()) {
      this.blend = target;
      this.morphFrom = target;
      this.morphTo = target;
      this.morphActive = false;
      this.baseDirty = true;
      this.baseValid = false;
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
    if (!animate || this.prefersReducedMotion()) {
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

    if (this.prefersReducedMotion()) {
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
    if (this.prefersReducedMotion()) {
      this.pulseTimeoutId = window.setTimeout(() => {
        this.pulseTimeoutId = null;
        this.pulse = null;
        this.requestRender();
      }, PULSE_DURATION_MS);
    }
    this.requestRender();
  }

  destroy(): void {
    this.atlasUnsub?.();
    this.atlasUnsub = null;
    this.resizeObserver.disconnect();
    window.removeEventListener("blur", this.handleWindowBlur);
    window.removeEventListener("resize", this.handleViewportResize);
    window.removeEventListener("scroll", this.handleScroll, { capture: true });
    window.visualViewport?.removeEventListener("resize", this.handleViewportResize);
    if (this.pulseTimeoutId !== null) {
      window.clearTimeout(this.pulseTimeoutId);
      this.pulseTimeoutId = null;
    }
    if (this.hoverThumbTimer !== null) {
      window.clearTimeout(this.hoverThumbTimer);
      this.hoverThumbTimer = null;
    }
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.baseCanvas.width = 0;
    this.baseCanvas.height = 0;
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

  private screenToWorld(sx: number, sy: number): { wx: number; wy: number } {
    const { originX, originY } = this.getViewportFrame();
    const bounds = this.getBlendedBounds();
    const scale = this.getBaseScale() * this.zoom;
    return {
      wx: bounds.cx + (sx - originX - this.panX) / scale,
      wy: bounds.cy + (sy - originY - this.panY) / scale,
    };
  }

  private updateCameraState(blend = this.blend): CameraState {
    const padX = clamp(this.cssWidth * 0.035, 10, 28);
    const padTop = clamp(this.cssHeight * 0.03, 10, 24);
    const hudReserve = this.cssHeight < 420 ? 48 : this.cssWidth <= 640 ? 48 : 52;
    const availW = Math.max(80, this.cssWidth - padX * 2);
    const availH = Math.max(80, this.cssHeight - padTop - hudReserve);
    const invBlend = 1 - blend;
    const cx = this.mapBounds.cx * invBlend + this.gridBounds.cx * blend;
    const cy = this.mapBounds.cy * invBlend + this.gridBounds.cy * blend;
    const spanX = this.mapBounds.spanX * invBlend + this.gridBounds.spanX * blend;
    const spanY = this.mapBounds.spanY * invBlend + this.gridBounds.spanY * blend;
    const baseScale = Math.max(80, Math.min(availW / spanX, availH / spanY));
    const scale = baseScale * this.zoom;
    const tileWorld = this.umapTileWorldSize * invBlend + this.gridTileWorldSize * blend;
    const sizePx = Math.max(4, tileWorld * scale);

    const cam = this.cam;
    cam.blend = blend;
    cam.invBlend = invBlend;
    cam.originX = this.cssWidth * 0.5;
    cam.originY = padTop + availH * 0.5;
    cam.cx = cx;
    cam.cy = cy;
    cam.scale = scale;
    cam.tileWorld = tileWorld;
    cam.sizePx = sizePx;
    cam.half = sizePx * 0.5;
    return cam;
  }

  private prefersReducedMotion(): boolean {
    return this.reducedMotionQuery ? this.reducedMotionQuery.matches : false;
  }

  private measureCanvasRect(): void {
    const rect = this.canvas.getBoundingClientRect();
    this.canvasRectLeft = rect.left;
    this.canvasRectTop = rect.top;
    this.canvasRectWidth = rect.width;
    this.canvasRectHeight = rect.height;
    this.canvasRectDirty = false;
  }

  private ensureCanvasRect(): void {
    if (this.canvasRectDirty) {
      this.measureCanvasRect();
    }
  }

  private zoomBy(factor: number): void {
    this.ensureCanvasRect();
    if (this.canvasRectWidth < 1 || this.canvasRectHeight < 1) return;
    const { originX, originY } = this.getViewportFrame();
    this.zoomAt(this.canvasRectLeft + originX, this.canvasRectTop + originY, factor);
  }

  private zoomAt(clientX: number, clientY: number, factor: number): void {
    this.ensureCanvasRect();
    const cx = clientX - this.canvasRectLeft;
    const cy = clientY - this.canvasRectTop;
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
    this.baseDirty = true;
    this.baseValid = false;
    this.zoomFrame = true;
    this.updateZoomControls();
    this.requestRender();
  }

  private updateZoomControls(): void {
    const zoomText = formatZoomPercent(this.zoom);
    if (zoomText !== this.lastZoomText) {
      this.lastZoomText = zoomText;
      this.zoomReadoutEl.textContent = zoomText;
    }
    const atMin = this.zoom <= MIN_ZOOM + 1e-3;
    const atMax = this.zoom >= MAX_ZOOM - 1e-3;
    const atDefault =
      !this.camAnim &&
      Math.abs(this.zoom - 1) < 1e-3 &&
      Math.abs(this.panX) < 0.5 &&
      Math.abs(this.panY) < 0.5;
    if (atMin !== this.lastAtMin) {
      this.lastAtMin = atMin;
      this.zoomOutBtn.setAttribute("aria-disabled", atMin ? "true" : "false");
    }
    if (atMax !== this.lastAtMax) {
      this.lastAtMax = atMax;
      this.zoomInBtn.setAttribute("aria-disabled", atMax ? "true" : "false");
    }
    if (atDefault !== this.lastAtDefault) {
      this.lastAtDefault = atDefault;
      this.zoomResetBtn.setAttribute("aria-disabled", atDefault ? "true" : "false");
    }
  }

  private updateCanvasSize(): void {
    if (!this.active) {
      return;
    }
    const target = this.canvas.parentElement ?? this.canvas;
    const rect = target.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) {
      return;
    }
    this.canvasRectLeft = rect.left;
    this.canvasRectTop = rect.top;
    this.canvasRectWidth = rect.width;
    this.canvasRectHeight = rect.height;
    this.canvasRectDirty = false;

    const width = Math.max(1, Math.round(rect.width));
    const height = Math.max(1, Math.round(rect.height));
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const sizeChanged = this.cssWidth !== width || this.cssHeight !== height || this.dpr !== dpr;

    this.cssWidth = width;
    this.cssHeight = height;
    this.dpr = dpr;

    const pixelW = Math.max(1, Math.round(width * dpr));
    const pixelH = Math.max(1, Math.round(height * dpr));
    if (this.canvas.width !== pixelW || this.canvas.height !== pixelH || sizeChanged) {
      this.canvas.width = pixelW;
      this.canvas.height = pixelH;
      this.baseDirty = true;
      this.baseValid = false;
    }
    this.requestRender();
  }

  private bindEvents(): void {
    window.addEventListener("blur", this.handleWindowBlur);
    window.addEventListener("resize", this.handleViewportResize);
    window.addEventListener("scroll", this.handleScroll, { capture: true, passive: true });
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
      this.measureCanvasRect();
      const x = e.clientX - this.canvasRectLeft;
      const y = e.clientY - this.canvasRectTop;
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
      // Zero layout reads during steady drags/hovers; refreshes only after scroll/layout invalidation.
      this.ensureCanvasRect();
      const x = e.clientX - this.canvasRectLeft;
      const y = e.clientY - this.canvasRectTop;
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
          const midClientX = this.canvasRectLeft + (pts[0].x + pts[1].x) * 0.5;
          const midClientY = this.canvasRectTop + (pts[0].y + pts[1].y) * 0.5;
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

      this.ensureCanvasRect();
      const x = e.clientX - this.canvasRectLeft;
      const y = e.clientY - this.canvasRectTop;

      if (this.dragPointerId === e.pointerId) {
        this.dragDistance = Math.max(
          this.dragDistance,
          Math.hypot(x - this.dragStartX, y - this.dragStartY),
        );
      }

      const insideCanvas = x >= 0 && x <= this.canvasRectWidth && y >= 0 && y <= this.canvasRectHeight;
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

      this.ensureCanvasRect();
      const x = e.clientX - this.canvasRectLeft;
      const y = e.clientY - this.canvasRectTop;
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

  private hitTest(sx: number, sy: number): TileNode | null {
    if (this.nodes.length === 0) return null;
    const cam = this.updateCameraState();
    const half = cam.half;

    if (cam.blend === 1 && cam.sizePx <= cam.scale / Math.max(this.gridCols, this.gridRows)) {
      const wx = cam.cx + (sx - cam.originX - this.panX) / cam.scale;
      const wy = cam.cy + (sy - cam.originY - this.panY) / cam.scale;
      const col = (wx * this.gridCols) | 0;
      const row = (wy * this.gridRows) | 0;
      if (col < 0 || col >= this.gridCols || row < 0 || row >= this.gridRows) {
        return null;
      }
      const node = this.gridLookup[row * this.gridCols + col];
      if (!node || !node.matched) return null;
      const nsx = cam.originX + (node.gridX - cam.cx) * cam.scale + this.panX;
      const nsy = cam.originY + (node.gridY - cam.cy) * cam.scale + this.panY;
      if (sx >= nsx - half && sx <= nsx + half && sy >= nsy - half && sy <= nsy + half) {
        return node;
      }
      return null;
    }

    if (cam.blend === 0) {
      const wx = cam.cx + (sx - cam.originX - this.panX) / cam.scale;
      const wy = cam.cy + (sy - cam.originY - this.panY) / cam.scale;
      const cols = this.umapBucketCols;
      const rows = this.umapBucketRows;
      const worldHalf = half / cam.scale;
      const rX = Math.max(1, Math.ceil(worldHalf * cols));
      const rY = Math.max(1, Math.ceil(worldHalf * rows));
      if (rX < 4 && rY < 4) {
        const bx0 = clamp((wx * cols) | 0, 0, cols - 1);
        const by0 = clamp((wy * rows) | 0, 0, rows - 1);
        let best: TileNode | null = null;
        const minBx = Math.max(0, bx0 - rX);
        const maxBx = Math.min(cols - 1, bx0 + rX);
        const minBy = Math.max(0, by0 - rY);
        const maxBy = Math.min(rows - 1, by0 + rY);
        for (let by = minBy; by <= maxBy; by += 1) {
          const rowOff = by * cols;
          for (let bx = minBx; bx <= maxBx; bx += 1) {
            const bucket = this.umapBuckets[rowOff + bx];
            for (let i = 0; i < bucket.length; i += 1) {
              const node = bucket[i];
              if (!node.matched) continue;
              if (best && node.order < best.order) continue;
              const nsx = cam.originX + (node.umapX - cam.cx) * cam.scale + this.panX;
              const nsy = cam.originY + (node.umapY - cam.cy) * cam.scale + this.panY;
              if (sx >= nsx - half && sx <= nsx + half && sy >= nsy - half && sy <= nsy + half) {
                best = node;
              }
            }
          }
        }
        return best;
      }
    }

    const invBlend = cam.invBlend;
    const blend = cam.blend;
    for (let i = this.nodes.length - 1; i >= 0; i -= 1) {
      const node = this.nodes[i];
      if (!node.matched) continue;
      const wx = node.umapX * invBlend + node.gridX * blend;
      const wy = node.umapY * invBlend + node.gridY * blend;
      const nsx = cam.originX + (wx - cam.cx) * cam.scale + this.panX;
      const nsy = cam.originY + (wy - cam.cy) * cam.scale + this.panY;
      if (sx >= nsx - half && sx <= nsx + half && sy >= nsy - half && sy <= nsy + half) {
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
    } else if (!this.hoverPreviewEl.hidden) {
      this.hoverPreviewEl.hidden = true;
    }
  }

  clearHover(): void {
    if (this.hoverThumbTimer !== null) {
      window.clearTimeout(this.hoverThumbTimer);
      this.hoverThumbTimer = null;
    }
    if (this.hoveredId !== null) {
      this.hoveredId = null;
      this.canvas.style.cursor = "grab";
      this.requestRender();
    }
    if (!this.hoverPreviewEl.hidden) {
      this.hoverPreviewEl.hidden = true;
    }
  }

  private drawHoverThumb(img: CanvasImageSource, sx: number, sy: number, sw: number, sh: number): void {
    this.hoverThumbCtx.fillStyle = "#0b0f17";
    this.hoverThumbCtx.fillRect(0, 0, 96, 96);
    this.hoverThumbCtx.drawImage(img, sx, sy, sw, sh, 0, 0, 96, 96);
  }

  private scheduleHoverThumbUpgrade(matrix: CatalogMatrix): void {
    if (this.hoverThumbTimer !== null) {
      window.clearTimeout(this.hoverThumbTimer);
      this.hoverThumbTimer = null;
    }
    const cached = this.hoverThumbCache.get(matrix.id);
    if (cached) {
      // Refresh insertion order for simple LRU eviction.
      this.hoverThumbCache.delete(matrix.id);
      this.hoverThumbCache.set(matrix.id, cached);
      this.drawHoverThumb(cached, 0, 0, cached.naturalWidth, cached.naturalHeight);
      return;
    }
    this.hoverThumbTimer = window.setTimeout(() => {
      this.hoverThumbTimer = null;
      if (this.lastPreviewId !== matrix.id || this.hoverPreviewEl.hidden || this.hoverThumbLoading.has(matrix.id)) {
        return;
      }
      this.hoverThumbLoading.add(matrix.id);
      const img = new Image();
      img.decoding = "async";
      img.onload = () => {
        this.hoverThumbLoading.delete(matrix.id);
        this.hoverThumbCache.set(matrix.id, img);
        if (this.hoverThumbCache.size > HOVER_THUMB_CACHE_MAX) {
          const oldest = this.hoverThumbCache.keys().next().value;
          if (oldest !== undefined) {
            this.hoverThumbCache.delete(oldest);
          }
        }
        if (this.lastPreviewId === matrix.id && !this.hoverPreviewEl.hidden) {
          this.drawHoverThumb(img, 0, 0, img.naturalWidth, img.naturalHeight);
        }
      };
      img.onerror = () => {
        this.hoverThumbLoading.delete(matrix.id);
      };
      img.src = assetUrl(matrix.thumbUrl);
    }, HOVER_THUMB_DEBOUNCE_MS);
  }

  private showHoverPreview(matrix: CatalogMatrix, sx: number, sy: number): void {
    const matrixChanged = this.lastPreviewId !== matrix.id;
    if (matrixChanged) {
      this.lastPreviewId = matrix.id;
      this.hoverIdEl.textContent = matrix.id;
      this.hoverKindEl.textContent = matrix.kind;
      this.hoverStatsEl.textContent = `${formatInteger(matrix.nrows)} × ${formatInteger(matrix.ncols)} · ${formatCompact(matrix.nnz)} NNZ`;
      this.hoverPropsEl.textContent = formatMatrixProperties(matrix);

      this.hoverThumbCtx.fillStyle = "#0b0f17";
      this.hoverThumbCtx.fillRect(0, 0, 96, 96);
      if (this.atlas) {
        this.atlas.drawTile(this.hoverThumbCtx, matrix.atlasIndex, 0, 0, 96, 96, 96);
      }
      this.scheduleHoverThumbUpgrade(matrix);
    }

    const wasHidden = this.hoverPreviewEl.hidden;
    this.hoverPreviewEl.hidden = false;
    // Measure layout only when content changes or transitions from hidden to avoid thrashing on pointermove.
    if (matrixChanged || wasHidden) {
      this.previewWidth = this.hoverPreviewEl.offsetWidth || 288;
      this.previewHeight = this.hoverPreviewEl.offsetHeight || 122;
    }

    const cardW = this.previewWidth;
    const cardH = this.previewHeight;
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
    if (!this.active || this.rafId !== null) return;
    this.rafId = requestAnimationFrame((now) => {
      this.rafId = null;
      this.renderFrame(now);
    });
  }

  private renderFrame(now: number): void {
    if (!this.active) return;
    let keepAnimating = false;

    if (this.morphActive) {
      const elapsed = now - this.morphStartTime;
      const t = clamp(elapsed / MORPH_DURATION_MS, 0, 1);
      const eased = easeInOutCubic(t);
      this.blend = this.morphFrom + (this.morphTo - this.morphFrom) * eased;
      this.baseDirty = true;
      this.baseValid = false;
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
      } else if (!this.prefersReducedMotion()) {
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

  private drawBaseTiles(
    ctx: CanvasRenderingContext2D,
    cam: CameraState,
    originX: number,
    originY: number,
    panX: number,
    panY: number,
    image: CanvasImageSource,
    tileSize: number,
    clipMinX: number,
    clipMinY: number,
    clipMaxX: number,
    clipMaxY: number,
  ): void {
    const { blend, invBlend, cx, cy, scale, sizePx, half } = cam;
    const pad = half + 1.5;
    const minVisX = clipMinX - pad;
    const maxVisX = clipMaxX + pad;
    const minVisY = clipMinY - pad;
    const maxVisY = clipMaxY + pad;
    const nodes = this.nodes;
    const matched = this.matchedVisible;
    const matchedX = this.matchedVisibleX;
    const matchedY = this.matchedVisibleY;
    const unmatched = this.unmatchedVisible;
    const unmatchedX = this.unmatchedVisibleX;
    const unmatchedY = this.unmatchedVisibleY;
    matched.length = 0;
    matchedX.length = 0;
    matchedY.length = 0;
    unmatched.length = 0;
    unmatchedX.length = 0;
    unmatchedY.length = 0;

    for (let i = 0; i < nodes.length; i += 1) {
      const node = nodes[i];
      const wx = node.umapX * invBlend + node.gridX * blend;
      const wy = node.umapY * invBlend + node.gridY * blend;
      const sx = originX + (wx - cx) * scale + panX;
      if (sx < minVisX || sx > maxVisX) continue;
      const sy = originY + (wy - cy) * scale + panY;
      if (sy < minVisY || sy > maxVisY) continue;

      const x = sx - half;
      const y = sy - half;
      if (node.matched) {
        matched.push(node);
        matchedX.push(x);
        matchedY.push(y);
      } else {
        unmatched.push(node);
        unmatchedX.push(x);
        unmatchedY.push(y);
      }
    }

    // Batched outer border fill pass avoids both thousands of drawImage/strokeRect state switches
    // and the severe Skia path-tessellation slowdown of a single multi-thousand-rect stroke().
    if (matched.length > 0) {
      ctx.fillStyle = TILE_BORDER_COLOR;
      const borderSize = sizePx + 1;
      for (let i = 0; i < matched.length; i += 1) {
        ctx.fillRect(matchedX[i] - 0.5, matchedY[i] - 0.5, borderSize, borderSize);
      }
      for (let i = 0; i < matched.length; i += 1) {
        const node = matched[i];
        ctx.drawImage(
          image,
          node.atlasCol * tileSize,
          node.atlasRow * tileSize,
          tileSize,
          tileSize,
          matchedX[i],
          matchedY[i],
          sizePx,
          sizePx,
        );
      }
    }

    if (unmatched.length > 0) {
      ctx.globalAlpha = 0.12;
      for (let i = 0; i < unmatched.length; i += 1) {
        const node = unmatched[i];
        ctx.drawImage(
          image,
          node.atlasCol * tileSize,
          node.atlasRow * tileSize,
          tileSize,
          tileSize,
          unmatchedX[i],
          unmatchedY[i],
          sizePx,
          sizePx,
        );
      }
      ctx.globalAlpha = 1;
    }
  }

  private drawSceneTo(
    ctx: CanvasRenderingContext2D,
    cam: CameraState,
    originX: number,
    originY: number,
    panX: number,
    panY: number,
    widthCss: number,
    heightCss: number,
    image: CanvasImageSource,
    tileSize: number,
    cull: boolean,
  ): void {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    // Background matching #0b0f17 so dark matrix tiles blend seamlessly into deep space
    ctx.fillStyle = "#0b0f17";
    ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.drawBaseTiles(
      ctx,
      cam,
      originX,
      originY,
      panX,
      panY,
      image,
      tileSize,
      cull ? 0 : -Infinity,
      cull ? 0 : -Infinity,
      cull ? widthCss : Infinity,
      cull ? heightCss : Infinity,
    );
  }

  private drawExposedStrip(
    cam: CameraState,
    panX: number,
    panY: number,
    image: CanvasImageSource,
    tileSize: number,
    px0: number,
    py0: number,
    px1: number,
    py1: number,
  ): void {
    const pw = px1 - px0;
    const ph = py1 - py0;
    if (pw <= 0 || ph <= 0) return;
    const bCtx = this.baseCtx;
    bCtx.save();
    bCtx.setTransform(1, 0, 0, 1, 0, 0);
    bCtx.globalAlpha = 1;
    bCtx.fillStyle = "#0b0f17";
    bCtx.fillRect(px0, py0, pw, ph);
    bCtx.beginPath();
    bCtx.rect(px0, py0, pw, ph);
    bCtx.clip();
    bCtx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.drawBaseTiles(
      bCtx,
      cam,
      cam.originX,
      cam.originY,
      panX,
      panY,
      image,
      tileSize,
      px0 / this.dpr,
      py0 / this.dpr,
      px1 / this.dpr,
      py1 / this.dpr,
    );
    bCtx.restore();
  }

  private blitFullBase(ctx: CanvasRenderingContext2D, dx: number, dy: number): void {
    const dstW = this.canvas.width;
    const dstH = this.canvas.height;
    const srcW = this.baseCanvas.width;
    const srcH = this.baseCanvas.height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#0b0f17";
    if (dx >= dstW || dy >= dstH || dx + srcW <= 0 || dy + srcH <= 0) {
      ctx.fillRect(0, 0, dstW, dstH);
      return;
    }
    if (dy > 0) {
      ctx.fillRect(0, 0, dstW, dy);
    }
    const bottomY = dy + srcH;
    if (bottomY < dstH) {
      ctx.fillRect(0, bottomY, dstW, dstH - bottomY);
    }
    const midY = Math.max(0, dy);
    const midH = Math.min(dstH, bottomY) - midY;
    if (midH > 0) {
      if (dx > 0) {
        ctx.fillRect(0, midY, dx, midH);
      }
      const rightX = dx + srcW;
      if (rightX < dstW) {
        ctx.fillRect(rightX, midY, dstW - rightX, midH);
      }
    }
    ctx.drawImage(this.baseCanvas, dx, dy);
  }

  private drawCachedBase(
    ctx: CanvasRenderingContext2D,
    cam: CameraState,
    image: CanvasImageSource,
    tileSize: number,
  ): void {
    const bounds = this.getBlendedBounds(cam.blend);
    const minTileMargin = Math.max(0, cam.sizePx - cam.tileWorld * cam.scale) + 4;
    const fullCssW = Math.ceil(bounds.spanX * cam.scale + minTileMargin);
    const fullCssH = Math.ceil(bounds.spanY * cam.scale + minTileMargin);
    const fullPixW = Math.max(1, Math.ceil(fullCssW * this.dpr));
    const fullPixH = Math.max(1, Math.ceil(fullCssH * this.dpr));
    const targetMode: "full" | "viewport" =
      fullPixW <= MAX_FULL_CACHE_DIM &&
      fullPixH <= MAX_FULL_CACHE_DIM &&
      fullPixW * fullPixH <= MAX_FULL_CACHE_PIXELS
        ? "full"
        : "viewport";

    const cacheMatches =
      this.baseValid &&
      !this.baseDirty &&
      this.baseMode === targetMode &&
      this.baseBlend === cam.blend &&
      this.baseZoom === this.zoom &&
      this.baseDpr === this.dpr &&
      this.baseAtlasTileSize === tileSize &&
      this.baseAtlasImage === image;

    if (targetMode === "full") {
      if (!cacheMatches || this.baseCanvas.width !== fullPixW || this.baseCanvas.height !== fullPixH) {
        if (this.baseCanvas.width !== fullPixW || this.baseCanvas.height !== fullPixH) {
          this.baseCanvas.width = fullPixW;
          this.baseCanvas.height = fullPixH;
        }
        this.baseOriginX = fullCssW * 0.5;
        this.baseOriginY = fullCssH * 0.5;
        this.drawSceneTo(
          this.baseCtx,
          cam,
          this.baseOriginX,
          this.baseOriginY,
          0,
          0,
          fullCssW,
          fullCssH,
          image,
          tileSize,
          false,
        );
        this.baseValid = true;
        this.baseDirty = false;
        this.baseMode = "full";
        this.baseBlend = cam.blend;
        this.baseZoom = this.zoom;
        this.baseDpr = this.dpr;
        this.baseAtlasTileSize = tileSize;
        this.baseAtlasImage = image;
      }
      const dx = Math.round((cam.originX + this.panX - this.baseOriginX) * this.dpr);
      const dy = Math.round((cam.originY + this.panY - this.baseOriginY) * this.dpr);
      this.blitFullBase(ctx, dx, dy);
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      return;
    }

    const pixW = this.canvas.width;
    const pixH = this.canvas.height;
    if (!cacheMatches || this.baseCanvas.width !== pixW || this.baseCanvas.height !== pixH) {
      if (this.baseCanvas.width !== pixW || this.baseCanvas.height !== pixH) {
        this.baseCanvas.width = pixW;
        this.baseCanvas.height = pixH;
      }
      this.drawSceneTo(
        this.baseCtx,
        cam,
        cam.originX,
        cam.originY,
        this.panX,
        this.panY,
        this.cssWidth,
        this.cssHeight,
        image,
        tileSize,
        true,
      );
      this.baseValid = true;
      this.baseDirty = false;
      this.baseMode = "viewport";
      this.baseBlend = cam.blend;
      this.baseZoom = this.zoom;
      this.baseDpr = this.dpr;
      this.baseAtlasTileSize = tileSize;
      this.baseAtlasImage = image;
      this.basePanX = this.panX;
      this.basePanY = this.panY;
    } else {
      const shiftX = Math.round((this.panX - this.basePanX) * this.dpr);
      const shiftY = Math.round((this.panY - this.basePanY) * this.dpr);
      if (Math.abs(shiftX) >= pixW || Math.abs(shiftY) >= pixH) {
        this.drawSceneTo(
          this.baseCtx,
          cam,
          cam.originX,
          cam.originY,
          this.panX,
          this.panY,
          this.cssWidth,
          this.cssHeight,
          image,
          tileSize,
          true,
        );
        this.basePanX = this.panX;
        this.basePanY = this.panY;
      } else if (shiftX !== 0 || shiftY !== 0) {
        this.basePanX += shiftX / this.dpr;
        this.basePanY += shiftY / this.dpr;
        this.baseCtx.setTransform(1, 0, 0, 1, 0, 0);
        this.baseCtx.globalAlpha = 1;
        this.baseCtx.drawImage(this.baseCanvas, shiftX, shiftY);
        if (shiftX > 0) {
          this.drawExposedStrip(cam, this.basePanX, this.basePanY, image, tileSize, 0, 0, shiftX, pixH);
        } else if (shiftX < 0) {
          this.drawExposedStrip(
            cam,
            this.basePanX,
            this.basePanY,
            image,
            tileSize,
            pixW + shiftX,
            0,
            pixW,
            pixH,
          );
        }
        const hx0 = shiftX > 0 ? shiftX : 0;
        const hx1 = shiftX < 0 ? pixW + shiftX : pixW;
        if (shiftY > 0) {
          this.drawExposedStrip(cam, this.basePanX, this.basePanY, image, tileSize, hx0, 0, hx1, shiftY);
        } else if (shiftY < 0) {
          this.drawExposedStrip(
            cam,
            this.basePanX,
            this.basePanY,
            image,
            tileSize,
            hx0,
            pixH + shiftY,
            hx1,
            pixH,
          );
        }
      }
    }

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.drawImage(this.baseCanvas, 0, 0);
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  }

  private draw(now: number): void {
    const ctx = this.ctx;
    if (!this.atlas || this.nodes.length === 0) {
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#0b0f17";
      ctx.fillRect(0, 0, this.cssWidth, this.cssHeight);
      return;
    }

    const cam = this.updateCameraState();
    const source = this.atlas.getSourceForSize(cam.sizePx * this.dpr, true);
    if (!source) {
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#0b0f17";
      ctx.fillRect(0, 0, this.cssWidth, this.cssHeight);
      return;
    }

    const hoveredNode = this.hoveredId ? this.nodeById.get(this.hoveredId) ?? null : null;
    const isZooming =
      this.zoomFrame || (this.camAnim !== null && Math.abs(this.camAnim.fromZoom - this.camAnim.toZoom) > 1e-6);
    this.zoomFrame = false;
    const useBaseCache = !this.morphActive && !isZooming;

    if (useBaseCache) {
      this.drawCachedBase(ctx, cam, source.image, source.tileSize);
    } else {
      this.baseValid = false;
      this.baseDirty = true;
      this.drawSceneTo(
        ctx,
        cam,
        cam.originX,
        cam.originY,
        this.panX,
        this.panY,
        this.cssWidth,
        this.cssHeight,
        source.image,
        source.tileSize,
        true,
      );
    }

    // Pass 2: Hover visual-similarity links + neighbor tiles + hovered tile
    if (hoveredNode) {
      ctx.fillStyle = HOVER_DIM_OVERLAY;
      ctx.fillRect(0, 0, this.cssWidth, this.cssHeight);

      const hsx = cam.originX + ((hoveredNode.umapX * cam.invBlend + hoveredNode.gridX * cam.blend) - cam.cx) * cam.scale + this.panX;
      const hsy = cam.originY + ((hoveredNode.umapY * cam.invBlend + hoveredNode.gridY * cam.blend) - cam.cy) * cam.scale + this.panY;
      this.drawSimilarLinks(ctx, hoveredNode, hsx, hsy, cam);

      const { image, tileSize } = source;
      const pad = 40 + cam.half;
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#f59e0b";
      for (let i = 0; i < hoveredNode.similarLinks.length; i += 1) {
        const neighbor = hoveredNode.similarLinks[i].node;
        const nsx = cam.originX + ((neighbor.umapX * cam.invBlend + neighbor.gridX * cam.blend) - cam.cx) * cam.scale + this.panX;
        const nsy = cam.originY + ((neighbor.umapY * cam.invBlend + neighbor.gridY * cam.blend) - cam.cy) * cam.scale + this.panY;
        if (nsx >= -pad && nsx <= this.cssWidth + pad && nsy >= -pad && nsy <= this.cssHeight + pad) {
          const x = nsx - cam.half;
          const y = nsy - cam.half;
          ctx.drawImage(image, neighbor.atlasCol * tileSize, neighbor.atlasRow * tileSize, tileSize, tileSize, x, y, cam.sizePx, cam.sizePx);
          ctx.strokeRect(x, y, cam.sizePx, cam.sizePx);
        }
      }

      const hSize = cam.sizePx * 1.08;
      const hx = hsx - hSize * 0.5;
      const hy = hsy - hSize * 0.5;
      ctx.drawImage(image, hoveredNode.atlasCol * tileSize, hoveredNode.atlasRow * tileSize, tileSize, tileSize, hx, hy, hSize, hSize);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(hx, hy, hSize, hSize);
    }

    // Pass 3: Locate on Map highlight
    if (this.pulse) {
      const target = this.nodeById.get(this.pulse.matrixId);
      if (target) {
        const tsx = cam.originX + ((target.umapX * cam.invBlend + target.gridX * cam.blend) - cam.cx) * cam.scale + this.panX;
        const tsy = cam.originY + ((target.umapY * cam.invBlend + target.gridY * cam.blend) - cam.cy) * cam.scale + this.panY;
        const sizePx = cam.sizePx;
        ctx.save();
        if (this.prefersReducedMotion()) {
          ctx.strokeStyle = "rgba(56, 189, 248, 0.95)";
          ctx.lineWidth = 3;
          ctx.strokeRect(tsx - sizePx * 0.56, tsy - sizePx * 0.56, sizePx * 1.12, sizePx * 1.12);
        } else {
          const progress = clamp((now - this.pulse.startTime) / this.pulse.duration, 0, 1);
          const wave = (progress * 3) % 1;
          const fade = 1 - progress;
          const radius = sizePx * 0.65 + wave * 34;

          ctx.strokeStyle = `rgba(56, 189, 248, ${(0.95 * fade * (1 - wave * 0.5)).toFixed(3)})`;
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(tsx, tsy, radius, 0, Math.PI * 2);
          ctx.stroke();

          ctx.strokeStyle = `rgba(250, 204, 21, ${(0.85 * fade).toFixed(3)})`;
          ctx.lineWidth = 2;
          ctx.strokeRect(tsx - sizePx * 0.55, tsy - sizePx * 0.55, sizePx * 1.1, sizePx * 1.1);
        }
        ctx.restore();
      }
    }
  }

  private drawSimilarLinks(
    ctx: CanvasRenderingContext2D,
    hoveredNode: TileNode,
    hsx: number,
    hsy: number,
    cam: CameraState,
  ): void {
    const links = hoveredNode.similarLinks;
    if (links.length === 0) return;

    ctx.save();
    ctx.lineCap = "round";

    for (let i = 0; i < links.length; i += 1) {
      const link = links[i];
      const neighbor = link.node;
      const idx = link.index;
      const tsx = cam.originX + ((neighbor.umapX * cam.invBlend + neighbor.gridX * cam.blend) - cam.cx) * cam.scale + this.panX;
      const tsy = cam.originY + ((neighbor.umapY * cam.invBlend + neighbor.gridY * cam.blend) - cam.cy) * cam.scale + this.panY;

      const dx = tsx - hsx;
      const dy = tsy - hsy;
      const dist = Math.hypot(dx, dy);
      if (dist < 1) continue;

      const nx = -dy / dist;
      const ny = dx / dist;
      const bend = Math.min(48, dist * 0.14) * (idx % 2 === 0 ? 1 : -1);
      const cpx = (hsx + tsx) * 0.5 + nx * bend;
      const cpy = (hsy + tsy) * 0.5 + ny * bend;

      const strength = clamp((link.score - 0.5) * 2, 0.35, 1);
      const coreWidth = idx < 3 ? 2.1 : 1.5;

      // Two-pass soft glow avoids expensive Canvas 2D shadowBlur Gaussian passes.
      ctx.beginPath();
      ctx.moveTo(hsx, hsy);
      ctx.quadraticCurveTo(cpx, cpy, tsx, tsy);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.18)";
      ctx.lineWidth = coreWidth + 4;
      ctx.stroke();

      ctx.strokeStyle =
        idx < 3
          ? `rgba(56, 189, 248, ${(0.5 + 0.4 * strength).toFixed(2)})`
          : `rgba(245, 158, 11, ${(0.4 + 0.35 * strength).toFixed(2)})`;
      ctx.lineWidth = coreWidth;
      ctx.stroke();
    }

    ctx.restore();
  }
}
