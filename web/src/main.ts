import "./styles.css";
import { SpriteAtlas } from "./atlas.ts";
import { CanvasMap } from "./canvas_map.ts";
import { CatalogView } from "./catalog_view.ts";
import { DetailModal } from "./detail_modal.ts";
import {
  assetUrl,
  filterAndSortMatrices,
  isValidSort,
  isValidView,
  parseHash,
  writeHash,
} from "./state.ts";
import type { CatalogData, CatalogMatrix, FilterState, ViewMode } from "./types.ts";

function requireEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required element #${id}`);
  }
  return el as T;
}

async function bootstrap(): Promise<void> {
  const headerSubtitle = requireEl<HTMLElement>("header-subtitle");
  const countIndicator = requireEl<HTMLElement>("count-indicator");
  const statusBanner = requireEl<HTMLElement>("status-banner");
  const resetViewBtn = requireEl<HTMLButtonElement>("reset-view-btn");
  const searchInput = requireEl<HTMLInputElement>("search-input");
  const kindSelect = requireEl<HTMLSelectElement>("kind-filter");
  const groupSelect = requireEl<HTMLSelectElement>("group-filter");
  const sortSelect = requireEl<HTMLSelectElement>("sort-select");
  const viewTabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>(".view-tab[data-view]"));

  const mapSection = requireEl<HTMLElement>("map-section");
  const mapCanvas = requireEl<HTMLCanvasElement>("map-canvas");
  const mapEmpty = requireEl<HTMLElement>("map-empty");
  const zoomReadout = requireEl<HTMLElement>("zoom-readout");
  const hoverPreview = requireEl<HTMLElement>("hover-preview");
  const hoverPreviewCanvas = requireEl<HTMLCanvasElement>("hover-preview-canvas");
  const hoverPreviewId = requireEl<HTMLElement>("hover-preview-id");
  const hoverPreviewKind = requireEl<HTMLElement>("hover-preview-kind");
  const hoverPreviewStats = requireEl<HTMLElement>("hover-preview-stats");
  const hoverPreviewLcc = requireEl<HTMLElement>("hover-preview-lcc");

  const cardsSection = requireEl<HTMLElement>("cards-section");
  const cardsGrid = requireEl<HTMLElement>("cards-grid");
  const cardsEmpty = requireEl<HTMLElement>("cards-empty");

  const detailDialog = requireEl<HTMLDialogElement>("detail-dialog");
  const detailTitle = requireEl<HTMLElement>("detail-title");
  const detailKindBadge = requireEl<HTMLElement>("detail-kind-badge");
  const detailLocateBtn = requireEl<HTMLButtonElement>("detail-locate-btn");
  const detailSuiteSparseLink = requireEl<HTMLAnchorElement>("detail-suitesparse-link");
  const detailCloseBtn = requireEl<HTMLButtonElement>("detail-close-btn");
  const viewerStage = requireEl<HTMLElement>("viewer-stage");
  const viewerLoading = requireEl<HTMLElement>("viewer-loading");
  const detailFullImg = requireEl<HTMLImageElement>("detail-full-img");
  const viewerZoomIn = requireEl<HTMLButtonElement>("viewer-zoom-in");
  const viewerZoomOut = requireEl<HTMLButtonElement>("viewer-zoom-out");
  const viewerZoomReset = requireEl<HTMLButtonElement>("viewer-zoom-reset");
  const viewerZoomReadout = requireEl<HTMLElement>("viewer-zoom-readout");
  const detailMetaGrid = requireEl<HTMLElement>("detail-meta-grid");
  const detailTelemetryGrid = requireEl<HTMLElement>("detail-telemetry-grid");
  const detailSimilarList = requireEl<HTMLElement>("detail-similar-list");

  const filterState: FilterState = {
    query: "",
    kind: "",
    group: "",
    sort: "name-asc",
  };

  let currentView: ViewMode = parseHash(window.location.hash).view;
  let currentMatrixId: string | null = parseHash(window.location.hash).matrixId;
  let catalog: CatalogData | null = null;
  const matrixById = new Map<string, CatalogMatrix>();

  const detailModal = new DetailModal({
    dialog: detailDialog,
    titleEl: detailTitle,
    kindBadgeEl: detailKindBadge,
    locateBtn: detailLocateBtn,
    suiteSparseLink: detailSuiteSparseLink,
    closeBtn: detailCloseBtn,
    viewerStage,
    viewerLoading,
    fullImg: detailFullImg,
    zoomInBtn: viewerZoomIn,
    zoomOutBtn: viewerZoomOut,
    zoomResetBtn: viewerZoomReset,
    zoomReadoutEl: viewerZoomReadout,
    metaGridEl: detailMetaGrid,
    telemetryGridEl: detailTelemetryGrid,
    similarListEl: detailSimilarList,
    onSelectSimilar: (matrix) => {
      openMatrixModal(matrix);
    },
    onLocateOnMap: (matrix) => {
      currentMatrixId = null;
      applyView("map", true);
      writeHash({ view: "map", matrixId: null });
      canvasMap.locateMatrix(matrix.id);
    },
    onUserClose: () => {
      currentMatrixId = null;
      writeHash({ view: currentView, matrixId: null });
    },
  });

  const canvasMap = new CanvasMap({
    canvas: mapCanvas,
    hoverPreviewEl: hoverPreview,
    hoverThumbCanvas: hoverPreviewCanvas,
    hoverIdEl: hoverPreviewId,
    hoverKindEl: hoverPreviewKind,
    hoverStatsEl: hoverPreviewStats,
    hoverLccEl: hoverPreviewLcc,
    zoomReadoutEl: zoomReadout,
    emptyEl: mapEmpty,
    isModalOpen: () => detailModal.isOpen,
    onSelectMatrix: (matrix) => {
      openMatrixModal(matrix);
    },
  });

  const catalogView = new CatalogView({
    sectionEl: cardsSection,
    gridEl: cardsGrid,
    emptyEl: cardsEmpty,
    onSelectMatrix: (matrix) => {
      openMatrixModal(matrix);
    },
  });

  function openMatrixModal(matrix: CatalogMatrix): void {
    currentMatrixId = matrix.id;
    detailModal.open(matrix);
    writeHash({ view: currentView, matrixId: matrix.id });
  }

  function applyView(view: ViewMode, animateMap: boolean): void {
    currentView = view;
    for (const btn of viewTabButtons) {
      const btnView = btn.dataset.view ?? "";
      const active = btnView === view;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }

    const isCards = view === "cards";
    mapSection.hidden = isCards;
    canvasMap.setActive(!isCards);
    catalogView.setActive(isCards);

    if (!isCards) {
      canvasMap.setLayoutMode(view === "grid" ? "grid" : "map", animateMap);
    }
  }

  function applyFilters(): void {
    if (!catalog) return;
    const filtered = filterAndSortMatrices(catalog.matrices, filterState);
    const matchedIds = new Set(filtered.map((m) => m.id));
    canvasMap.setMatchedIds(matchedIds);
    catalogView.setMatrices(filtered);
    countIndicator.textContent = `Showing ${filtered.length} of ${catalog.matrices.length} matrices`;
  }

  function populateDropdowns(data: CatalogData): void {
    const kindCounts = new Map<string, number>();
    const groupCounts = new Map<string, number>();
    for (const m of data.matrices) {
      kindCounts.set(m.kind, (kindCounts.get(m.kind) ?? 0) + 1);
      groupCounts.set(m.group, (groupCounts.get(m.group) ?? 0) + 1);
    }

    const kinds = Array.from(kindCounts.entries()).sort(
      (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
    );
    const kindFrag = document.createDocumentFragment();
    const allKindsOpt = document.createElement("option");
    allKindsOpt.value = "";
    allKindsOpt.textContent = `All Kinds (${kinds.length})`;
    kindFrag.appendChild(allKindsOpt);
    for (const [kind, count] of kinds) {
      const opt = document.createElement("option");
      opt.value = kind;
      opt.textContent = `${kind} (${count})`;
      kindFrag.appendChild(opt);
    }
    kindSelect.replaceChildren(kindFrag);

    const groups = Array.from(groupCounts.entries()).sort((a, b) =>
      a[0].localeCompare(b[0], "en", { sensitivity: "base" }),
    );
    const groupFrag = document.createDocumentFragment();
    const allGroupsOpt = document.createElement("option");
    allGroupsOpt.value = "";
    allGroupsOpt.textContent = `All Groups (${groups.length})`;
    groupFrag.appendChild(allGroupsOpt);
    for (const [group, count] of groups) {
      const opt = document.createElement("option");
      opt.value = group;
      opt.textContent = `${group} (${count})`;
      groupFrag.appendChild(opt);
    }
    groupSelect.replaceChildren(groupFrag);
  }

  function syncRouteFromHash(animateMap: boolean): void {
    const route = parseHash(window.location.hash);
    applyView(route.view, animateMap);

    if (route.matrixId) {
      const matrix = matrixById.get(route.matrixId);
      if (matrix) {
        currentMatrixId = matrix.id;
        detailModal.open(matrix);
        return;
      }
    }

    currentMatrixId = null;
    detailModal.closeSilently();
  }

  // Apply initial view state before fetching so inactive Cards section stays hidden
  applyView(currentView, false);

  for (const btn of viewTabButtons) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.view ?? "";
      if (!isValidView(next)) return;
      applyView(next, true);
      writeHash({ view: next, matrixId: currentMatrixId });
    });
  }

  searchInput.addEventListener("input", () => {
    filterState.query = searchInput.value;
    applyFilters();
  });

  kindSelect.addEventListener("change", () => {
    filterState.kind = kindSelect.value;
    applyFilters();
  });

  groupSelect.addEventListener("change", () => {
    filterState.group = groupSelect.value;
    applyFilters();
  });

  sortSelect.addEventListener("change", () => {
    if (isValidSort(sortSelect.value)) {
      filterState.sort = sortSelect.value;
      applyFilters();
    }
  });

  resetViewBtn.addEventListener("click", () => {
    filterState.query = "";
    filterState.kind = "";
    filterState.group = "";
    filterState.sort = "name-asc";
    searchInput.value = "";
    kindSelect.value = "";
    groupSelect.value = "";
    sortSelect.value = "name-asc";
    applyFilters();
    canvasMap.resetCamera(true);
  });

  window.addEventListener("hashchange", () => {
    if (!catalog) return;
    syncRouteFromHash(true);
  });

  try {
    // Strictly 2 initial requests: catalog.json and images/atlas_128.webp
    const resp = await fetch(assetUrl("data/catalog.json"));
    if (!resp.ok) {
      throw new Error(`Failed to fetch catalog.json (HTTP ${resp.status})`);
    }
    const loadedCatalog = (await resp.json()) as CatalogData;
    const atlas = await SpriteAtlas.load(loadedCatalog.atlas);

    catalog = loadedCatalog;
    matrixById.clear();
    for (const m of loadedCatalog.matrices) {
      matrixById.set(m.id, m);
    }

    headerSubtitle.textContent = `${loadedCatalog.matrices.length} Square Matrices (1M–10M NNZ) · ${loadedCatalog.summary.method} · ${loadedCatalog.summary.embedding}`;

    populateDropdowns(loadedCatalog);
    canvasMap.setData(loadedCatalog, atlas);
    detailModal.setCatalog(loadedCatalog.matrices, atlas);
    applyFilters();
    syncRouteFromHash(false);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    statusBanner.textContent = `Unable to load catalog data: ${message}`;
    statusBanner.hidden = false;
    countIndicator.textContent = "Catalog unavailable";
  }
}

void bootstrap();
