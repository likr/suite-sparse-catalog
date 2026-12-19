import { assetUrl, formatCompact } from "./state.ts";
import type { CatalogMatrix } from "./types.ts";

export interface CatalogViewOptions {
  sectionEl: HTMLElement;
  toolbarEl: HTMLElement;
  gridEl: HTMLElement;
  emptyEl: HTMLElement;
  onSelectMatrix: (matrix: CatalogMatrix) => void;
}

const CHUNK_THRESHOLD = 500;
const CHUNK_SIZE = 160;

export class CatalogView {
  private readonly sectionEl: HTMLElement;
  private readonly toolbarEl: HTMLElement;
  private readonly gridEl: HTMLElement;
  private readonly emptyEl: HTMLElement;
  private readonly onSelectMatrix: (matrix: CatalogMatrix) => void;

  private active = false;
  private dirty = true;
  private items: CatalogMatrix[] = [];
  private renderToken = 0;
  private renderRafId: number | null = null;

  constructor(options: CatalogViewOptions) {
    this.sectionEl = options.sectionEl;
    this.toolbarEl = options.toolbarEl;
    this.gridEl = options.gridEl;
    this.emptyEl = options.emptyEl;
    this.onSelectMatrix = options.onSelectMatrix;
    this.sectionEl.hidden = true;
  }

  setActive(active: boolean): void {
    this.active = active;
    this.sectionEl.hidden = !active;
    if (!active && this.renderRafId !== null) {
      cancelAnimationFrame(this.renderRafId);
      this.renderRafId = null;
      this.renderToken += 1;
      this.dirty = true;
    }
    if (active && this.dirty) {
      this.render();
    }
  }

  setMatrices(matrices: CatalogMatrix[]): void {
    this.items = matrices;
    this.dirty = true;
    if (this.active) {
      this.render();
    }
  }

  private render(): void {
    if (this.renderRafId !== null) {
      cancelAnimationFrame(this.renderRafId);
      this.renderRafId = null;
    }
    const token = ++this.renderToken;
    this.dirty = false;
    this.gridEl.replaceChildren();

    if (this.items.length === 0) {
      this.toolbarEl.hidden = true;
      this.emptyEl.hidden = false;
      return;
    }
    this.toolbarEl.hidden = false;
    this.emptyEl.hidden = true;

    const appendRange = (start: number, end: number): void => {
      const fragment = document.createDocumentFragment();
      for (let i = start; i < end; i += 1) {
        fragment.appendChild(this.createCard(this.items[i]));
      }
      this.gridEl.appendChild(fragment);
    };

    if (this.items.length <= CHUNK_THRESHOLD) {
      appendRange(0, this.items.length);
      return;
    }

    let cursor = Math.min(CHUNK_SIZE, this.items.length);
    appendRange(0, cursor);

    const step = (): void => {
      this.renderRafId = null;
      if (token !== this.renderToken || !this.active) {
        return;
      }
      const next = Math.min(cursor + CHUNK_SIZE, this.items.length);
      appendRange(cursor, next);
      cursor = next;
      if (cursor < this.items.length) {
        this.renderRafId = requestAnimationFrame(step);
      }
    };

    if (cursor < this.items.length) {
      this.renderRafId = requestAnimationFrame(step);
    }
  }

  private createCard(matrix: CatalogMatrix): HTMLButtonElement {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "matrix-card";
    card.addEventListener("click", () => this.onSelectMatrix(matrix));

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
