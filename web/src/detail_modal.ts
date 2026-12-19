import { SpriteAtlas } from "./atlas.ts";
import { assetUrl, formatInteger, formatMatrixProperties, formatZoomPercent } from "./state.ts";
import type { CatalogMatrix } from "./types.ts";

export interface DetailModalOptions {
  dialog: HTMLDialogElement;
  detailBodyEl: HTMLElement;
  metaColumnEl: HTMLElement;
  titleEl: HTMLElement;
  kindBadgeEl: HTMLElement;
  locateBtn: HTMLButtonElement;
  suiteSparseLink: HTMLAnchorElement;
  closeBtn: HTMLButtonElement;
  viewerStage: HTMLElement;
  viewerLoading: HTMLElement;
  viewerLoadingText: HTMLElement;
  fullImg: HTMLImageElement;
  zoomInBtn: HTMLButtonElement;
  zoomOutBtn: HTMLButtonElement;
  zoomResetBtn: HTMLButtonElement;
  zoomReadoutEl: HTMLElement;
  metaGridEl: HTMLElement;
  similarListEl: HTMLElement;
  onSelectSimilar: (matrix: CatalogMatrix) => void;
  onLocateOnMap: (matrix: CatalogMatrix) => void;
  onUserClose: () => void;
}

const MIN_VIEWER_SCALE = 1;
const MAX_VIEWER_SCALE = 10;
const ZOOM_BUTTON_FACTOR = 1.35;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function createPlaceholderImage(): HTMLImageElement {
  const img = document.createElement("img");
  img.id = "detail-full-img";
  img.className = "viewer-img";
  img.alt = "";
  img.draggable = false;
  img.hidden = true;
  return img;
}

function formatResidencyLabel(residency?: string): string | null {
  if (!residency) return null;
  const low = residency.trim().toLowerCase();
  if (low === "incore" || low === "in-core" || low === "in_core") {
    return "In-Core";
  }
  if (low === "outofcore" || low === "out-of-core" || low === "out_of_core" || low === "ooc") {
    return "Out-of-Core";
  }
  return residency;
}

function formatLayoutLabel(matrix: CatalogMatrix): string {
  const method = matrix.layout?.method || "DegTether";
  const residency = formatResidencyLabel(matrix.layout?.residency);
  return residency ? `${method} (${residency})` : method;
}

export class DetailModal {
  private readonly opts: DetailModalOptions;
  private fullImg: HTMLImageElement;
  private matrixById = new Map<string, CatalogMatrix>();
  private atlas: SpriteAtlas | null = null;
  private atlasUnsub: (() => void) | null = null;
  private similarThumbs: Array<{ canvas: HTMLCanvasElement; atlasIndex: number }> = [];
  private currentMatrix: CatalogMatrix | null = null;
  private suppressNextCloseCallback = false;
  private imageLoadToken = 0;
  private activeLoader: HTMLImageElement | null = null;
  private resizeObserver: ResizeObserver;

  private viewerScale = 1;
  private viewerTx = 0;
  private viewerTy = 0;
  private dragging = false;
  private dragPointerId: number | null = null;
  private dragLastX = 0;
  private dragLastY = 0;
  private activePointers = new Map<number, { x: number; y: number }>();
  private pinchLastDist = 0;

  constructor(options: DetailModalOptions) {
    this.opts = options;
    this.fullImg = options.fullImg;
    this.resizeObserver = new ResizeObserver(() => {
      if (this.opts.dialog.open) {
        this.applyViewerTransform();
      }
    });
    this.resizeObserver.observe(this.opts.viewerStage);
    this.applyViewerTransform();
    this.bindEvents();
  }

  get isOpen(): boolean {
    return this.opts.dialog.open;
  }

  setCatalog(matrices: readonly CatalogMatrix[], atlas: SpriteAtlas): void {
    this.atlasUnsub?.();
    this.atlas = atlas;
    this.atlasUnsub = atlas.onUpgrade(() => {
      if (this.opts.dialog.open && this.currentMatrix) {
        this.redrawSimilarThumbs();
      }
    });
    this.matrixById.clear();
    for (const m of matrices) {
      this.matrixById.set(m.id, m);
    }
  }

  open(matrix: CatalogMatrix): void {
    const wasOpen = this.opts.dialog.open;
    const switching = !wasOpen || this.currentMatrix?.id !== matrix.id;
    if (!wasOpen) {
      this.suppressNextCloseCallback = false;
    }
    this.currentMatrix = matrix;

    if (switching) {
      this.resetViewerTransform();
      this.renderMatrixDetails(matrix);
    }

    if (!wasOpen) {
      this.opts.dialog.showModal();
    }

    // Reset scroll after showModal() so display:none does not ignore the write on reopen.
    if (switching) {
      this.opts.detailBodyEl.scrollTop = 0;
      this.opts.metaColumnEl.scrollTop = 0;
    }
  }

  closeSilently(): void {
    this.currentMatrix = null;
    this.similarThumbs = [];
    this.endViewerDrag();
    this.clearViewerImage();
    this.resetViewerTransform();
    if (this.opts.dialog.open) {
      this.suppressNextCloseCallback = true;
      this.opts.dialog.close();
    }
  }

  private bindEvents(): void {
    const {
      dialog,
      closeBtn,
      locateBtn,
      viewerStage,
      zoomInBtn,
      zoomOutBtn,
      zoomResetBtn,
    } = this.opts;

    closeBtn.addEventListener("click", () => {
      if (dialog.open) {
        this.currentMatrix = null;
        this.endViewerDrag();
        this.clearViewerImage();
        this.resetViewerTransform();
        dialog.close("close-button");
      }
    });

    locateBtn.addEventListener("click", () => {
      const target = this.currentMatrix;
      if (!target) return;
      this.currentMatrix = null;
      this.endViewerDrag();
      this.clearViewerImage();
      this.resetViewerTransform();
      if (dialog.open) {
        this.suppressNextCloseCallback = true;
        dialog.close("locate");
      }
      this.opts.onLocateOnMap(target);
    });

    dialog.addEventListener("close", () => {
      // Ignore stale queued close events if the dialog was already reopened synchronously.
      if (dialog.open) {
        return;
      }
      this.endViewerDrag();
      this.clearViewerImage();
      this.resetViewerTransform();
      dialog.returnValue = "";
      if (this.suppressNextCloseCallback) {
        this.suppressNextCloseCallback = false;
        return;
      }
      this.currentMatrix = null;
      this.similarThumbs = [];
      this.opts.onUserClose();
    });

    dialog.addEventListener("keydown", (e) => {
      if (!dialog.open || e.ctrlKey || e.metaKey || e.altKey) return;
      switch (e.key) {
        case "+":
        case "=":
          e.preventDefault();
          this.zoomViewerBy(ZOOM_BUTTON_FACTOR);
          break;
        case "-":
        case "_":
          e.preventDefault();
          this.zoomViewerBy(1 / ZOOM_BUTTON_FACTOR);
          break;
        case "0":
          e.preventDefault();
          this.resetViewerTransform();
          break;
      }
    });

    // Safari fallback for browsers without <dialog closedby="any">
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const isOutside = (e: MouseEvent) => {
        const rect = dialog.getBoundingClientRect();
        return (
          e.clientX < rect.left ||
          e.clientX > rect.right ||
          e.clientY < rect.top ||
          e.clientY > rect.bottom
        );
      };
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = e.button === 0 && isOutside(e);
      });
      dialog.addEventListener("pointercancel", () => {
        pressedOutside = false;
      });
      // Dismiss on click (not pointerup) so touch compatibility click events do not
      // pass through to underlying controls after the dialog leaves the top layer.
      dialog.addEventListener("click", (e) => {
        const shouldClose =
          pressedOutside && e.button === 0 && e.target === dialog && isOutside(e) && dialog.open;
        pressedOutside = false;
        if (shouldClose) {
          dialog.close("backdrop");
        }
      });
      dialog.addEventListener("close", () => {
        pressedOutside = false;
      });
    }

    // Viewer zoom buttons
    zoomInBtn.addEventListener("click", () => {
      if (zoomInBtn.getAttribute("aria-disabled") === "true") return;
      this.zoomViewerBy(ZOOM_BUTTON_FACTOR);
    });
    zoomOutBtn.addEventListener("click", () => {
      if (zoomOutBtn.getAttribute("aria-disabled") === "true") return;
      this.zoomViewerBy(1 / ZOOM_BUTTON_FACTOR);
    });
    zoomResetBtn.addEventListener("click", () => {
      if (zoomResetBtn.getAttribute("aria-disabled") === "true") return;
      this.resetViewerTransform();
    });

    // Viewer drag pan, pinch zoom & wheel zoom
    viewerStage.style.touchAction = "pan-y";
    viewerStage.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this.activePointers.size === 2) {
        this.dragging = false;
        this.dragPointerId = null;
        viewerStage.classList.remove("is-dragging");
        this.pinchLastDist = this.computePinchDistance();
        return;
      }

      if (this.activePointers.size > 2) {
        this.dragging = false;
        this.dragPointerId = null;
        return;
      }

      // At 100% fit zoom, panning is disabled (and touch swipes scroll the modal smoothly).
      if (this.viewerScale <= 1.001) {
        return;
      }

      try {
        viewerStage.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic or already-ended pointers that cannot be captured.
      }
      this.dragging = true;
      this.dragPointerId = e.pointerId;
      this.dragLastX = e.clientX;
      this.dragLastY = e.clientY;
      viewerStage.classList.add("is-dragging");
    });

    viewerStage.addEventListener("pointermove", (e) => {
      if (this.activePointers.has(e.pointerId)) {
        this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }

      if (this.activePointers.size === 2) {
        const pts = Array.from(this.activePointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this.pinchLastDist > 0 && dist > 0) {
          const origin = this.getViewerOrigin();
          const midX = (pts[0].x + pts[1].x) * 0.5 - origin.clientX;
          const midY = (pts[0].y + pts[1].y) * 0.5 - origin.clientY;
          this.zoomViewerAt(dist / this.pinchLastDist, midX, midY);
        }
        this.pinchLastDist = dist;
        return;
      }

      if (!this.dragging || this.dragPointerId !== e.pointerId) return;
      if (e.pointerType === "mouse" && (e.buttons & 1) === 0) {
        this.endViewerDrag();
        return;
      }
      const dx = e.clientX - this.dragLastX;
      const dy = e.clientY - this.dragLastY;
      this.dragLastX = e.clientX;
      this.dragLastY = e.clientY;
      this.viewerTx += dx;
      this.viewerTy += dy;
      this.applyViewerTransform();
    });

    const endDrag = (e: PointerEvent) => {
      this.activePointers.delete(e.pointerId);
      if (this.activePointers.size < 2) {
        this.pinchLastDist = 0;
      }
      if (this.dragPointerId !== e.pointerId) return;
      this.dragging = false;
      this.dragPointerId = null;
      viewerStage.classList.remove("is-dragging");
    };
    viewerStage.addEventListener("pointerup", endDrag);
    viewerStage.addEventListener("pointercancel", endDrag);
    viewerStage.addEventListener("lostpointercapture", (e) => {
      if (e.pointerType === "mouse" && (e.buttons & 1) !== 0) return;
      endDrag(e);
    });
    viewerStage.addEventListener("contextmenu", () => {
      this.endViewerDrag();
    });

    viewerStage.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 120 : e.deltaY;
        const factor = Math.exp(-delta * 0.002);
        const origin = this.getViewerOrigin();
        const cx = e.clientX - origin.clientX;
        const cy = e.clientY - origin.clientY;
        this.zoomViewerAt(factor, cx, cy);
      },
      { passive: false },
    );

    viewerStage.addEventListener("dblclick", (e) => {
      if (this.viewerScale > 1.05) {
        this.resetViewerTransform();
      } else {
        const origin = this.getViewerOrigin();
        this.zoomViewerAt(2.5, e.clientX - origin.clientX, e.clientY - origin.clientY);
      }
    });
  }

  private clearViewerImage(): void {
    this.imageLoadToken += 1;
    if (this.activeLoader) {
      this.activeLoader.onload = null;
      this.activeLoader.onerror = null;
      this.activeLoader = null;
    }
    const blank = createPlaceholderImage();
    this.fullImg.replaceWith(blank);
    this.fullImg = blank;

    this.opts.viewerLoading.hidden = true;
    this.opts.viewerLoading.classList.remove("is-error");
    this.opts.viewerLoading.removeAttribute("role");
    this.opts.viewerLoadingText.textContent = "Loading…";
  }

  private loadViewerImage(matrix: CatalogMatrix): void {
    // Replace any previous <img> immediately so closed/previous artwork can never linger.
    this.clearViewerImage();

    const token = this.imageLoadToken;
    const fullSrc = assetUrl(matrix.fullUrl);
    const { viewerLoading, viewerLoadingText } = this.opts;

    viewerLoadingText.textContent = "Loading…";
    viewerLoading.hidden = false;

    const loader = new Image();
    this.activeLoader = loader;
    loader.id = "detail-full-img";
    loader.className = "viewer-img";
    loader.draggable = false;
    loader.decoding = "async";
    loader.fetchPriority = "high";
    loader.dataset.matrixId = matrix.id;
    loader.alt = `${matrix.id} (${matrix.kind}) visual structure`;

    let settled = false;

    const commitIfCurrent = () => {
      if (settled || this.imageLoadToken !== token || this.currentMatrix?.id !== matrix.id) {
        return;
      }
      settled = true;
      loader.onload = null;
      loader.onerror = null;
      if (this.activeLoader === loader) {
        this.activeLoader = null;
      }
      this.fullImg.replaceWith(loader);
      this.fullImg = loader;
      this.applyViewerTransform();
      viewerLoading.hidden = true;
    };

    const handleError = () => {
      if (settled || this.imageLoadToken !== token || this.currentMatrix?.id !== matrix.id) {
        return;
      }
      settled = true;
      loader.onload = null;
      loader.onerror = null;
      if (this.activeLoader === loader) {
        this.activeLoader = null;
      }
      viewerLoading.classList.add("is-error");
      viewerLoading.setAttribute("role", "alert");
      viewerLoadingText.textContent = "Failed to load image.";
      viewerLoading.hidden = false;
    };

    loader.onload = () => {
      if (typeof loader.decode === "function") {
        loader.decode().then(commitIfCurrent, () => {
          if (loader.naturalWidth > 0) {
            commitIfCurrent();
          } else {
            handleError();
          }
        });
      } else {
        commitIfCurrent();
      }
    };
    loader.onerror = handleError;
    loader.src = fullSrc;

    // Fresh Image() instance has never held prior artwork, so a synchronous cache hit is safe.
    if (loader.complete && loader.naturalWidth > 0) {
      commitIfCurrent();
    }
  }

  private computePinchDistance(): number {
    const pts = Array.from(this.activePointers.values());
    if (pts.length < 2) return 0;
    return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  }

  private endViewerDrag(): void {
    this.activePointers.clear();
    this.pinchLastDist = 0;
    this.dragging = false;
    this.dragPointerId = null;
    this.opts.viewerStage.classList.remove("is-dragging");
  }

  private zoomViewerBy(factor: number): void {
    this.zoomViewerAt(factor, 0, 0);
  }

  private zoomViewerAt(factor: number, offsetX: number, offsetY: number): void {
    const nextScale = clamp(this.viewerScale * factor, MIN_VIEWER_SCALE, MAX_VIEWER_SCALE);
    if (Math.abs(nextScale - this.viewerScale) < 1e-4) return;
    const ratio = nextScale / this.viewerScale;
    this.viewerTx = offsetX - (offsetX - this.viewerTx) * ratio;
    this.viewerTy = offsetY - (offsetY - this.viewerTy) * ratio;
    this.viewerScale = nextScale;
    if (this.viewerScale <= 1.001) {
      this.viewerScale = 1;
      this.viewerTx = 0;
      this.viewerTy = 0;
    }
    this.applyViewerTransform();
  }

  private resetViewerTransform(): void {
    this.viewerScale = 1;
    this.viewerTx = 0;
    this.viewerTy = 0;
    this.applyViewerTransform();
  }

  private getViewerContentBox(): {
    clientX: number;
    clientY: number;
    availW: number;
    availH: number;
  } {
    const stage = this.opts.viewerStage;
    const rect = stage.getBoundingClientRect();
    const cs = getComputedStyle(stage);
    const padL = Number.parseFloat(cs.paddingLeft) || 0;
    const padR = Number.parseFloat(cs.paddingRight) || 0;
    const padT = Number.parseFloat(cs.paddingTop) || 0;
    const padB = Number.parseFloat(cs.paddingBottom) || 0;
    const availW = Math.max(1, rect.width - padL - padR);
    const availH = Math.max(1, rect.height - padT - padB);
    return {
      clientX: rect.left + padL + availW * 0.5,
      clientY: rect.top + padT + availH * 0.5,
      availW,
      availH,
    };
  }

  private getViewerOrigin(): { clientX: number; clientY: number } {
    const box = this.getViewerContentBox();
    return { clientX: box.clientX, clientY: box.clientY };
  }

  private clampViewerPan(): void {
    if (this.viewerScale <= 1.001) {
      this.viewerScale = 1;
      this.viewerTx = 0;
      this.viewerTy = 0;
      return;
    }

    const rect = this.opts.viewerStage.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return;

    const { availW, availH } = this.getViewerContentBox();
    const natW = this.fullImg.naturalWidth || 1;
    const natH = this.fullImg.naturalHeight || 1;
    const fit = Math.min(availW / natW, availH / natH);
    const dispW = natW * fit;
    const dispH = natH * fit;

    const maxTx = Math.max(0, (dispW * this.viewerScale - availW) * 0.5);
    const maxTy = Math.max(0, (dispH * this.viewerScale - availH) * 0.5);
    this.viewerTx = clamp(this.viewerTx, -maxTx, maxTx);
    this.viewerTy = clamp(this.viewerTy, -maxTy, maxTy);
  }

  private applyViewerTransform(): void {
    this.clampViewerPan();
    const pannable = this.viewerScale > 1.001;
    this.fullImg.style.transform = `translate3d(${this.viewerTx.toFixed(1)}px, ${this.viewerTy.toFixed(1)}px, 0) scale(${this.viewerScale.toFixed(4)})`;
    this.opts.zoomReadoutEl.textContent = formatZoomPercent(this.viewerScale);
    this.opts.viewerStage.style.touchAction = pannable ? "none" : "pan-y";
    this.opts.viewerStage.classList.toggle("is-pannable", pannable);
    if (!pannable) {
      this.opts.viewerStage.classList.remove("is-dragging");
    }

    const atMin = this.viewerScale <= MIN_VIEWER_SCALE + 1e-3;
    const atMax = this.viewerScale >= MAX_VIEWER_SCALE - 1e-3;
    const atDefault =
      Math.abs(this.viewerScale - 1) < 1e-3 &&
      Math.abs(this.viewerTx) < 0.5 &&
      Math.abs(this.viewerTy) < 0.5;
    this.opts.zoomOutBtn.setAttribute("aria-disabled", atMin ? "true" : "false");
    this.opts.zoomInBtn.setAttribute("aria-disabled", atMax ? "true" : "false");
    this.opts.zoomResetBtn.setAttribute("aria-disabled", atDefault ? "true" : "false");
  }

  private renderMatrixDetails(matrix: CatalogMatrix): void {
    this.opts.titleEl.textContent = matrix.id;
    this.opts.kindBadgeEl.textContent = matrix.kind;
    this.opts.suiteSparseLink.href = matrix.suiteSparseUrl;

    this.loadViewerImage(matrix);

    const avgPerRow = matrix.nnz / Math.max(1, matrix.nrows);

    this.renderKeyValues(this.opts.metaGridEl, [
      ["Group", matrix.group],
      ["Kind", matrix.kind],
      ["Dimensions", `${formatInteger(matrix.nrows)} × ${formatInteger(matrix.ncols)}`],
      ["Nonzeros (NNZ)", formatInteger(matrix.nnz)],
      ["LCC Vertices", formatInteger(matrix.vLcc)],
      ["LCC Edges", formatInteger(matrix.eLcc)],
      ["Avg NNZ / Row", avgPerRow.toFixed(1)],
      ["Pattern Symmetry", `${(matrix.patternSymmetry * 100).toFixed(1)}%`],
      ["Numeric Symmetry", `${(matrix.numericSymmetry * 100).toFixed(1)}%`],
      ["Layout", formatLayoutLabel(matrix)],
      ["Properties", formatMatrixProperties(matrix)],
    ]);

    this.renderSimilarCards(matrix);
  }

  private renderKeyValues(container: HTMLElement, rows: ReadonlyArray<readonly [string, string]>): void {
    const frag = document.createDocumentFragment();
    for (const [label, value] of rows) {
      const item = document.createElement("div");
      item.className = "meta-item";

      const dt = document.createElement("dt");
      dt.textContent = label;

      const dd = document.createElement("dd");
      dd.textContent = value;

      item.append(dt, dd);
      frag.appendChild(item);
    }
    container.replaceChildren(frag);
  }

  private redrawSimilarThumbs(): void {
    if (!this.atlas) return;
    for (const entry of this.similarThumbs) {
      const tCtx = entry.canvas.getContext("2d");
      if (!tCtx) continue;
      tCtx.fillStyle = "#0b0f17";
      tCtx.fillRect(0, 0, 96, 96);
      this.atlas.drawTile(tCtx, entry.atlasIndex, 0, 0, 96, 96);
    }
  }

  private renderSimilarCards(matrix: CatalogMatrix): void {
    this.atlas?.requestTier(64);
    this.similarThumbs = [];
    const frag = document.createDocumentFragment();

    for (const sim of matrix.topSimilar) {
      const neighbor = this.matrixById.get(sim.id);
      if (!neighbor) continue;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "similar-card";
      btn.addEventListener("click", () => {
        this.opts.onSelectSimilar(neighbor);
      });

      const thumb = document.createElement("canvas");
      thumb.className = "similar-thumb";
      thumb.width = 96;
      thumb.height = 96;
      thumb.setAttribute("aria-hidden", "true");
      const tCtx = thumb.getContext("2d");
      if (tCtx) {
        tCtx.fillStyle = "#0b0f17";
        tCtx.fillRect(0, 0, 96, 96);
        if (this.atlas) {
          this.atlas.drawTile(tCtx, neighbor.atlasIndex, 0, 0, 96, 96);
        }
      }
      this.similarThumbs.push({ canvas: thumb, atlasIndex: neighbor.atlasIndex });

      const info = document.createElement("div");
      info.className = "similar-info";

      const name = document.createElement("div");
      name.className = "similar-id";
      name.textContent = neighbor.id;

      const sub = document.createElement("div");
      sub.className = "similar-sub";
      sub.textContent = neighbor.kind;

      info.append(name, sub);
      btn.append(thumb, info);
      frag.appendChild(btn);
    }

    if (frag.childElementCount === 0) {
      const empty = document.createElement("p");
      empty.className = "similar-empty";
      empty.textContent = "No visual neighbors available.";
      this.opts.similarListEl.replaceChildren(empty);
      return;
    }

    this.opts.similarListEl.replaceChildren(frag);
  }
}
