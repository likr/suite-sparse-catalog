import type { CatalogMatrix, FilterState, RouteState, SortMode, ViewMode } from "./types.ts";

interface MatrixSearchMeta {
  haystack: string;
  isBipartite: boolean;
  nameRank: number;
}

const ID_COLLATOR = new Intl.Collator("en", { sensitivity: "base" });
const searchMetaCache = new WeakMap<CatalogMatrix, MatrixSearchMeta>();

function buildSearchMeta(matrix: CatalogMatrix, nameRank = -1): MatrixSearchMeta {
  const isBipartite = matrix.isBipartite ?? matrix.nrows !== matrix.ncols;
  const parts = [matrix.id, matrix.kind, matrix.group, matrix.name];
  if (isBipartite) {
    parts.push("bipartite");
  }
  return {
    haystack: parts.join("\0").toLowerCase(),
    isBipartite,
    nameRank,
  };
}

function getSearchMeta(matrix: CatalogMatrix): MatrixSearchMeta {
  let meta = searchMetaCache.get(matrix);
  if (!meta) {
    meta = buildSearchMeta(matrix);
    searchMetaCache.set(matrix, meta);
  }
  return meta;
}

export function prepareCatalogIndex(matrices: readonly CatalogMatrix[]): void {
  const sorted = [...matrices].sort((a, b) => ID_COLLATOR.compare(a.id, b.id));
  for (let i = 0; i < sorted.length; i += 1) {
    const matrix = sorted[i];
    searchMetaCache.set(matrix, buildSearchMeta(matrix, i));
  }
}

export function assetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL || "/";
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return `${normalizedBase}${relativePath.replace(/^\/+/, "")}`;
}

export function isValidView(value: string | null): value is ViewMode {
  return value === "map" || value === "grid" || value === "cards";
}

export function isValidSort(value: string): value is SortMode {
  return (
    value === "name-asc" ||
    value === "nnz-desc" ||
    value === "nnz-asc" ||
    value === "size-desc" ||
    value === "size-asc"
  );
}

export function parseHash(hash: string): RouteState {
  const raw = hash.startsWith("#") ? hash.slice(1) : hash;
  if (!raw) {
    return { view: "map", matrixId: null };
  }

  let view: ViewMode = "map";
  let matrixId: string | null = null;

  for (const part of raw.split("&")) {
    if (!part) continue;
    const eqIdx = part.indexOf("=");
    if (eqIdx === -1) continue;
    const key = decodeURIComponent(part.slice(0, eqIdx));
    const val = decodeURIComponent(part.slice(eqIdx + 1));
    if (key === "view" && isValidView(val)) {
      view = val;
    } else if (key === "matrix" && val.trim()) {
      matrixId = val.trim();
    }
  }

  return { view, matrixId };
}

export function formatHash(route: RouteState): string {
  const params = [`view=${route.view}`];
  if (route.matrixId) {
    const encoded = encodeURIComponent(route.matrixId).replace(/%2F/gi, "/");
    params.push(`matrix=${encoded}`);
  }
  return `#${params.join("&")}`;
}

export function writeHash(route: RouteState, replace = false): void {
  const target = formatHash(route);
  if (window.location.hash === target) return;
  if (replace) {
    window.history.replaceState(null, "", target);
  } else {
    window.location.hash = target;
  }
}

function compareById(a: CatalogMatrix, b: CatalogMatrix): number {
  const ma = getSearchMeta(a);
  const mb = getSearchMeta(b);
  if (ma.nameRank >= 0 && mb.nameRank >= 0) {
    return ma.nameRank - mb.nameRank;
  }
  return ID_COLLATOR.compare(a.id, b.id);
}

export function matchesFilter(matrix: CatalogMatrix, filter: FilterState): boolean {
  return matchesNormalizedFilter(matrix, filter.kind, filter.group, filter.query.trim().toLowerCase());
}

function matchesNormalizedFilter(
  matrix: CatalogMatrix,
  kind: string,
  group: string,
  normalizedQuery: string,
): boolean {
  if (kind && matrix.kind !== kind) {
    return false;
  }
  if (group && matrix.group !== group) {
    return false;
  }
  if (normalizedQuery) {
    return getSearchMeta(matrix).haystack.includes(normalizedQuery);
  }
  return true;
}

export function compareMatrices(a: CatalogMatrix, b: CatalogMatrix, sort: SortMode): number {
  switch (sort) {
    case "name-asc":
      return compareById(a, b);
    case "nnz-desc":
      return b.nnz - a.nnz || compareById(a, b);
    case "nnz-asc":
      return a.nnz - b.nnz || compareById(a, b);
    case "size-desc":
      return b.nrows - a.nrows || compareById(a, b);
    case "size-asc":
      return a.nrows - b.nrows || compareById(a, b);
  }
}

export function filterMatrices(
  matrices: readonly CatalogMatrix[],
  filter: FilterState,
): CatalogMatrix[] {
  const normalizedQuery = filter.query.trim().toLowerCase();
  const filtered: CatalogMatrix[] = [];
  for (let i = 0; i < matrices.length; i += 1) {
    const m = matrices[i];
    if (matchesNormalizedFilter(m, filter.kind, filter.group, normalizedQuery)) {
      filtered.push(m);
    }
  }
  return filtered;
}

export function sortMatrices(matrices: CatalogMatrix[], sort: SortMode): CatalogMatrix[] {
  matrices.sort((a, b) => compareMatrices(a, b, sort));
  return matrices;
}

export function filterAndSortMatrices(
  matrices: readonly CatalogMatrix[],
  filter: FilterState,
): CatalogMatrix[] {
  return sortMatrices(filterMatrices(matrices, filter), filter.sort);
}

export function formatInteger(n: number): string {
  return n.toLocaleString("en-US");
}

export function formatCompact(n: number): string {
  if (n >= 999_950) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

export function formatZoomPercent(scale: number): string {
  return `${Math.round(scale * 100)}%`;
}

export function formatMatrixProperties(matrix: CatalogMatrix): string {
  const flags: string[] = [matrix.isReal ? "Real" : "Complex"];
  if (matrix.isBipartite ?? matrix.nrows !== matrix.ncols) flags.push("Bipartite");
  if (matrix.isBinary) flags.push("Binary");
  if (matrix.is2d3d) flags.push("2D/3D");
  if (matrix.isSpd) flags.push("SPD");
  return flags.join(" · ");
}
