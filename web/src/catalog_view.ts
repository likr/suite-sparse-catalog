import { assetUrl, formatCompact } from "./state.ts";
import type { CatalogMatrix } from "./types.ts";

export interface CatalogViewOptions {
  sectionEl: HTMLElement;
  toolbarEl: HTMLElement;
  gridEl: HTMLElement;
  emptyEl: HTMLElement;
  onSelectMatrix: (matrix: CatalogMatrix) => void;
}

const INITIAL_BATCH = 60;
const PAGE_BATCH = 60;
const CARD_CACHE_MAX = 180;
const SENTINEL_ROOT_MARGIN = "900px 0px";

export class CatalogView {
  private readonly sectionEl: HTMLElement;
  private readonly toolbarEl: HTMLElement;
  private readonly gridEl: HTMLElement;
  private readonly emptyEl: HTMLElement;
  private readonly onSelectMatrix: (matrix: CatalogMatrix) => void;
  private readonly footerEl: HTMLDivElement;
  private readonly loadMoreBtn: HTMLButtonElement;
  private readonly matrixById = new Map<string, CatalogMatrix>();
  private readonly cardCache = new Map<string, HTMLButtonElement>();
  private readonly observer: IntersectionObserver | null;

  private active = false;
  private dirty = true;
  private items: CatalogMatrix[] = [];
  private cursor = 0;

  constructor(options: CatalogViewOptions) {
    this.sectionEl = options.sectionEl;
    this.toolbarEl = options.toolbarEl;
    this.gridEl = options.gridEl;
    this.emptyEl = options.emptyEl;
    this.onSelectMatrix = options.onSelectMatrix;
    this.sectionEl.hidden = true;

    this.footerEl = document.createElement("div");
    this.footerEl.className = "cards-footer";
    this.footerEl.hidden = true;

    this.loadMoreBtn = document.createElement("button");
    this.loadMoreBtn.type = "button";
    this.loadMoreBtn.className = "btn btn-secondary cards-load-more";
    this.loadMoreBtn.addEventListener("click", () => {
      this.appendNextBatch(PAGE_BATCH);
    });
    this.footerEl.appendChild(this.loadMoreBtn);
    this.sectionEl.appendChild(this.footerEl);

    // Single delegated click handler avoids attaching thousands of per-card listeners.
    this.gridEl.addEventListener("click", (e) => {
      const target = e.target;
      if (!(target instanceof Element)) return;
      const card = target.closest<HTMLButtonElement>("button.matrix-card");
      if (!card || !this.gridEl.contains(card)) return;
      const id = card.dataset.matrixId;
      if (!id) return;
      const matrix = this.matrixById.get(id);
      if (matrix) {
        this.onSelectMatrix(matrix);
      }
    });

    if (typeof IntersectionObserver !== "undefined") {
      this.observer = new IntersectionObserver(
        (entries) => {
          if (!this.active || this.cursor >= this.items.length) return;
          for (const entry of entries) {
            if (entry.isIntersecting) {
              this.appendNextBatch(PAGE_BATCH);
              break;
            }
          }
        },
        { rootMargin: SENTINEL_ROOT_MARGIN },
      );
    } else {
      this.observer = null;
    }
  }

  setActive(active: boolean): void {
    this.active = active;
    this.sectionEl.hidden = !active;
    if (!active) {
      this.observer?.disconnect();
      return;
    }
    if (this.dirty) {
      this.render();
    } else {
      this.syncObserver();
    }
  }

  setMatrices(matrices: CatalogMatrix[]): void {
    this.items = matrices;
    this.matrixById.clear();
    for (let i = 0; i < matrices.length; i += 1) {
      this.matrixById.set(matrices[i].id, matrices[i]);
    }
    this.dirty = true;
    if (this.active) {
      this.render();
    }
  }

  destroy(): void {
    this.observer?.disconnect();
    this.cardCache.clear();
  }

  private getOrCreateCard(matrix: CatalogMatrix): HTMLButtonElement {
    const cached = this.cardCache.get(matrix.id);
    if (cached) {
      // Refresh LRU insertion order.
      this.cardCache.delete(matrix.id);
      this.cardCache.set(matrix.id, cached);
      return cached;
    }
    const card = this.createCard(matrix);
    this.cardCache.set(matrix.id, card);
    return card;
  }

  private trimCardCache(): void {
    if (this.cardCache.size <= CARD_CACHE_MAX) return;
    for (const [id, el] of this.cardCache) {
      if (this.cardCache.size <= CARD_CACHE_MAX) break;
      if (el.parentNode !== this.gridEl) {
        this.cardCache.delete(id);
      }
    }
  }

  private render(): void {
    this.observer?.disconnect();
    this.dirty = false;

    if (this.items.length === 0) {
      this.cursor = 0;
      this.gridEl.replaceChildren();
      this.toolbarEl.hidden = true;
      this.emptyEl.hidden = false;
      this.footerEl.hidden = true;
      this.trimCardCache();
      return;
    }

    this.toolbarEl.hidden = false;
    this.emptyEl.hidden = true;
    const end = Math.min(INITIAL_BATCH, this.items.length);

    // Reconcile mounted cards in place so rapid filtering/sorting reuses decoded <img> nodes.
    let nodeCursor: ChildNode | null = this.gridEl.firstChild;
    for (let i = 0; i < end; i += 1) {
      const card = this.getOrCreateCard(this.items[i]);
      if (nodeCursor === card) {
        nodeCursor = nodeCursor.nextSibling;
      } else {
        this.gridEl.insertBefore(card, nodeCursor);
      }
    }
    while (nodeCursor) {
      const next = nodeCursor.nextSibling;
      this.gridEl.removeChild(nodeCursor);
      nodeCursor = next;
    }

    this.cursor = end;
    this.trimCardCache();
    this.updateFooter();
    this.syncObserver();
  }

  private appendNextBatch(batchSize: number): void {
    if (this.cursor >= this.items.length) {
      this.updateFooter();
      this.observer?.disconnect();
      return;
    }
    const end = Math.min(this.cursor + batchSize, this.items.length);
    const fragment = document.createDocumentFragment();
    for (let i = this.cursor; i < end; i += 1) {
      fragment.appendChild(this.getOrCreateCard(this.items[i]));
    }
    this.gridEl.appendChild(fragment);
    this.cursor = end;
    this.trimCardCache();
    this.updateFooter();
    this.syncObserver();
  }

  private updateFooter(): void {
    const remaining = this.items.length - this.cursor;
    if (remaining <= 0) {
      this.footerEl.hidden = true;
      return;
    }
    this.loadMoreBtn.textContent = `Show more (${remaining} remaining)`;
    this.footerEl.hidden = false;
  }

  private syncObserver(): void {
    if (!this.observer) return;
    this.observer.disconnect();
    if (this.active && this.cursor < this.items.length) {
      this.observer.observe(this.footerEl);
    }
  }

  private createCard(matrix: CatalogMatrix): HTMLButtonElement {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "matrix-card";
    card.dataset.matrixId = matrix.id;

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "card-thumb-wrap";

    const img = document.createElement("img");
    img.className = "card-thumb";
    img.src = assetUrl(matrix.thumbUrl);
    img.loading = "lazy";
    img.decoding = "async";
    img.width = 256;
    img.height = 256;
    img.alt = "";
    thumbWrap.appendChild(img);

    const body = document.createElement("div");
    body.className = "card-body";

    const titleRow = document.createElement("div");
    titleRow.className = "card-title";
    titleRow.textContent = matrix.id;

    const badge = document.createElement("span");
    badge.className = "kind-badge card-kind";
    badge.textContent = matrix.kind;

    const stats = document.createElement("div");
    stats.className = "card-stats";
    stats.append(
      this.makeStat("Rows", formatCompact(matrix.nrows)),
      this.makeStat("NNZ", formatCompact(matrix.nnz)),
      this.makeStat("Sym", `${Math.round(matrix.patternSymmetry * 100)}%`),
    );

    body.append(titleRow, badge, stats);
    card.append(thumbWrap, body);
    return card;
  }

  private makeStat(label: string, value: string): HTMLElement {
    const cell = document.createElement("div");
    cell.className = "card-stat";

    const k = document.createElement("span");
    k.className = "card-stat-label";
    k.textContent = label;

    const v = document.createElement("span");
    v.className = "card-stat-value";
    v.textContent = value;

    cell.append(k, v);
    return cell;
  }
}
