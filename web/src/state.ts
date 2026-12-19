import type { CatalogMatrix, FilterState, RouteState, SortMode, ViewMode } from "./types.ts";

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

export function matchesFilter(matrix: CatalogMatrix, filter: FilterState): boolean {
  if (filter.kind && matrix.kind !== filter.kind) {
    return false;
  }
  if (filter.group && matrix.group !== filter.group) {
    return false;
  }
  const q = filter.query.trim().toLowerCase();
  if (q) {
    const hayId = matrix.id.toLowerCase();
    const hayKind = matrix.kind.toLowerCase();
    const hayGroup = matrix.group.toLowerCase();
    const hayName = matrix.name.toLowerCase();
    const isBip = matrix.isBipartite ?? matrix.nrows !== matrix.ncols;
    if (
      !hayId.includes(q) &&
      !hayKind.includes(q) &&
      !hayGroup.includes(q) &&
      !hayName.includes(q) &&
      !(isBip && "bipartite".includes(q))
    ) {
      return false;
    }
  }
  return true;
}

export function compareMatrices(a: CatalogMatrix, b: CatalogMatrix, sort: SortMode): number {
  switch (sort) {
    case "name-asc":
      return a.id.localeCompare(b.id, "en", { sensitivity: "base" });
    case "nnz-desc":
      return b.nnz - a.nnz || a.id.localeCompare(b.id);
    case "nnz-asc":
      return a.nnz - b.nnz || a.id.localeCompare(b.id);
    case "size-desc":
      return b.nrows - a.nrows || a.id.localeCompare(b.id);
    case "size-asc":
      return a.nrows - b.nrows || a.id.localeCompare(b.id);
  }
}

export function filterAndSortMatrices(
  matrices: readonly CatalogMatrix[],
  filter: FilterState,
): CatalogMatrix[] {
  const filtered = matrices.filter((m) => matchesFilter(m, filter));
  filtered.sort((a, b) => compareMatrices(a, b, filter.sort));
  return filtered;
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
