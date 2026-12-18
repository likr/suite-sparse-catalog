import { assetUrl, formatCompact } from "./state.ts";
import type { CatalogMatrix } from "./types.ts";

export interface CatalogViewOptions {
  sectionEl: HTMLElement;
  toolbarEl: HTMLElement;
  gridEl: HTMLElement;
  emptyEl: HTMLElement;
  onSelectMatrix: (matrix: CatalogMatrix) => void;
}

export class CatalogView {
  private readonly sectionEl: HTMLElement;
  private readonly toolbarEl: HTMLElement;
  private readonly gridEl: HTMLElement;
  private readonly emptyEl: HTMLElement;
  private readonly onSelectMatrix: (matrix: CatalogMatrix) => void;

  private active = false;
  private dirty = true;
  private items: CatalogMatrix[] = [];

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
    this.dirty = false;
    this.gridEl.replaceChildren();

    if (this.items.length === 0) {
      this.toolbarEl.hidden = true;
      this.emptyEl.hidden = false;
      return;
    }
    this.toolbarEl.hidden = false;
    this.emptyEl.hidden = true;

    const fragment = document.createDocumentFragment();
    for (const matrix of this.items) {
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
      fragment.appendChild(card);
    }

    this.gridEl.appendChild(fragment);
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
