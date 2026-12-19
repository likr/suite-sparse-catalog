export interface MatrixLayoutInfo {
  method: string;
  backend: string;
  residency?: string;
  optMs: number;
  prepMs: number;
  totalMs: number;
  peakRssMb: number;
  metalAllocMb: number;
}

export interface SimilarRef {
  id: string;
  score: number;
}

export interface CatalogMatrix {
  id: string;
  slug: string;
  group: string;
  name: string;
  kind: string;
  nrows: number;
  ncols: number;
  nnz: number;
  isBipartite?: boolean;
  isReal: boolean;
  isBinary: boolean;
  is2d3d: boolean;
  isSpd: boolean;
  patternSymmetry: number;
  numericSymmetry: number;
  vLcc: number;
  eLcc: number;
  rawComponents: number;
  layout: MatrixLayoutInfo;
  umap: {
    x: number;
    y: number;
  };
  grid: {
    col: number;
    row: number;
  };
  atlasIndex: number;
  topSimilar: SimilarRef[];
  thumbUrl: string;
  fullUrl: string;
  suiteSparseUrl: string;
}

export interface SkippedMatrix {
  id: string;
  group: string;
  name: string;
  reason: string;
}

export interface CatalogSummary {
  totalMatched: number;
  renderedCount: number;
  skippedCount: number;
  failedCount: number;
  groupsCount: number;
  kindsCount: number;
  method: string;
  embedding: string;
  umapParams: {
    nNeighbors: number;
    minDist: number;
    metric: string;
    randomState: number;
  };
}

export interface CatalogAtlas {
  url: string;
  tileSize: number;
  cols: number;
  rows: number;
}

export interface CatalogGrid {
  cols: number;
  rows: number;
}

export interface CatalogData {
  version: number;
  generatedAt: string;
  summary: CatalogSummary;
  atlas: CatalogAtlas;
  grid: CatalogGrid;
  matrices: CatalogMatrix[];
  skipped: SkippedMatrix[];
}

export type ViewMode = "map" | "grid" | "cards";

export type SortMode =
  | "name-asc"
  | "nnz-desc"
  | "nnz-asc"
  | "size-desc"
  | "size-asc";

export interface FilterState {
  query: string;
  kind: string;
  group: string;
  sort: SortMode;
}

export interface RouteState {
  view: ViewMode;
  matrixId: string | null;
}
