import "./styles.css";
import { SpriteAtlas } from "./atlas.ts";
import { CanvasMap } from "./canvas_map.ts";
import { CatalogView } from "./catalog_view.ts";
import { DetailModal } from "./detail_modal.ts";
import {
  assetUrl,
  filterMatrices,
  isValidSort,
  isValidView,
  matchesFilter,
  parseHash,
  prepareCatalogIndex,
  sortMatrices,
  writeHash,
} from "./state.ts";
import type { CatalogData, CatalogMatrix, FilterState, ViewMode } from "./types.ts";

const BASE_DOCUMENT_TITLE = "SuiteSparse Visual Catalog";

function requireEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required element #${id}`);
  }
  return el as T;
}

function setupToolbarFallback(toolbar: HTMLElement): void {
  const items = Array.from(toolbar.querySelectorAll<HTMLButtonElement>("button"));
  if (items.length === 0) return;

  items.forEach((btn, idx) => {
    btn.tabIndex = idx === 0 ? 0 : -1;
  });

  toolbar.addEventListener("focusin", (e) => {
    const target = e.target;
    if (!(target instanceof HTMLButtonElement) || !items.includes(target)) return;
    items.forEach((btn) => {
      btn.tabIndex = btn === target ? 0 : -1;
    });
  });

  toolbar.addEventListener("keydown", (e) => {
    const target = e.target;
    if (!(target instanceof HTMLButtonElement)) return;
    const idx = items.indexOf(target);
    if (idx === -1) return;

    const rtl = getComputedStyle(toolbar).direction === "rtl";
    let nextIdx = -1;
    if (e.key === "ArrowRight") {
      nextIdx = (idx + (rtl ? -1 : 1) + items.length) % items.length;
    } else if (e.key === "ArrowLeft") {
      nextIdx = (idx + (rtl ? 1 : -1) + items.length) % items.length;
    } else if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = items.length - 1;
    } else {
      return;
    }

    e.preventDefault();
    items[nextIdx].focus();
  });
}

async function bootstrap(): Promise<void> {
  const appShell = requireEl<HTMLElement>("app-shell");
  const topHeader = requireEl<HTMLElement>("top-header");
  const countIndicator = requireEl<HTMLElement>("count-indicator");
  const srStatus = requireEl<HTMLElement>("sr-status");
  const statusBanner = requireEl<HTMLElement>("status-banner");
  const filtersToggleBtn = requireEl<HTMLButtonElement>("filters-toggle-btn");
  const clearFiltersBtn = requireEl<HTMLButtonElement>("clear-filters-btn");
  const searchInput = requireEl<HTMLInputElement>("search-input");
  const kindSelect = requireEl<HTMLSelectElement>("kind-filter");
  const groupSelect = requireEl<HTMLSelectElement>("group-filter");
  const sortSelect = requireEl<HTMLSelectElement>("sort-select");
  const viewTablist = requireEl<HTMLElement>("view-tablist");
  const viewTabs = Array.from(viewTablist.querySelectorAll<HTMLButtonElement>('[role="tab"][data-view]'));

  const mapSection = requireEl<HTMLElement>("map-section");
  const mapCanvas = requireEl<HTMLCanvasElement>("map-canvas");
  const mapEmpty = requireEl<HTMLElement>("map-empty");
  const mapEmptyClearBtn = requireEl<HTMLButtonElement>("map-empty-clear");
  const mapZoomControls = requireEl<HTMLElement>("map-zoom-controls");
  const zoomReadout = requireEl<HTMLElement>("zoom-readout");
  const mapZoomIn = requireEl<HTMLButtonElement>("map-zoom-in");
  const mapZoomOut = requireEl<HTMLButtonElement>("map-zoom-out");
  const mapZoomReset = requireEl<HTMLButtonElement>("map-zoom-reset");
  const hoverPreview = requireEl<HTMLElement>("hover-preview");
  const hoverPreviewCanvas = requireEl<HTMLCanvasElement>("hover-preview-canvas");
  const hoverPreviewId = requireEl<HTMLElement>("hover-preview-id");
  const hoverPreviewKind = requireEl<HTMLElement>("hover-preview-kind");
  const hoverPreviewStats = requireEl<HTMLElement>("hover-preview-stats");
  const hoverPreviewProps = requireEl<HTMLElement>("hover-preview-props");

  const cardsSection = requireEl<HTMLElement>("cards-section");
  const cardsToolbar = requireEl<HTMLElement>("cards-toolbar");
  const cardsGrid = requireEl<HTMLElement>("cards-grid");
  const cardsEmpty = requireEl<HTMLElement>("cards-empty");
  const cardsEmptyClearBtn = requireEl<HTMLButtonElement>("cards-empty-clear");

  const detailDialog = requireEl<HTMLDialogElement>("detail-dialog");
  const detailBody = requireEl<HTMLElement>("detail-body");
  const detailMetaColumn = requireEl<HTMLElement>("detail-meta-column");
  const detailTitle = requireEl<HTMLElement>("detail-title");
  const detailKindBadge = requireEl<HTMLElement>("detail-kind-badge");
  const detailLocateBtn = requireEl<HTMLButtonElement>("detail-locate-btn");
  const detailSuiteSparseLink = requireEl<HTMLAnchorElement>("detail-suitesparse-link");
  const detailCloseBtn = requireEl<HTMLButtonElement>("detail-close-btn");
  const viewerStage = requireEl<HTMLElement>("viewer-stage");
  const viewerLoading = requireEl<HTMLElement>("viewer-loading");
  const viewerLoadingText = requireEl<HTMLElement>("viewer-loading-text");
  const detailFullImg = requireEl<HTMLImageElement>("detail-full-img");
  const viewerZoomControls = requireEl<HTMLElement>("viewer-zoom-controls");
  const viewerZoomIn = requireEl<HTMLButtonElement>("viewer-zoom-in");
  const viewerZoomOut = requireEl<HTMLButtonElement>("viewer-zoom-out");
  const viewerZoomReset = requireEl<HTMLButtonElement>("viewer-zoom-reset");
  const viewerZoomReadout = requireEl<HTMLElement>("viewer-zoom-readout");
  const detailMetaGrid = requireEl<HTMLElement>("detail-meta-grid");
  const detailSimilarList = requireEl<HTMLElement>("detail-similar-list");

  const supportsFocusgroup = "focusGroup" in HTMLElement.prototype;
  let statusAnnounceTimer: number | null = null;

  const filterState: FilterState = {
    query: "",
    kind: "",
    group: "",
    sort: "name-asc",
  };

  let currentView: ViewMode = parseHash(window.location.hash).view;
  let currentMatrixId: string | null = parseHash(window.location.hash).matrixId;
  let catalog: CatalogData | null = null;
  let cachedFiltered: CatalogMatrix[] = [];
  let cardsDataDirty = true;
  let mapDataDirty = true;
  let filtersOpen = false;
  const matrixById = new Map<string, CatalogMatrix>();

  function setFiltersOpen(open: boolean): void {
    filtersOpen = open;
    topHeader.classList.toggle("is-filters-open", open);
    filtersToggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function getActiveFilterCount(): number {
    let activeCount = 0;
    if (filterState.query.trim()) activeCount += 1;
    if (filterState.kind) activeCount += 1;
    if (filterState.group) activeCount += 1;
    return activeCount;
  }

  function updateFilterControls(): void {
    const activeCount = getActiveFilterCount();
    filtersToggleBtn.textContent = activeCount > 0 ? `Filters (${activeCount})` : "Filters";
    filtersToggleBtn.classList.toggle("has-active-filters", activeCount > 0);
    clearFiltersBtn.hidden = activeCount === 0;
  }

  function clearFilters(announce = true): void {
    filterState.query = "";
    filterState.kind = "";
    filterState.group = "";
    searchInput.value = "";
    kindSelect.value = "";
    groupSelect.value = "";
    setFiltersOpen(false);
    applyFilters(announce);
  }

  function scheduleStatusAnnouncement(message: string): void {
    if (statusAnnounceTimer !== null) {
      window.clearTimeout(statusAnnounceTimer);
    }
    statusAnnounceTimer = window.setTimeout(() => {
      statusAnnounceTimer = null;
      if (!detailModal.isOpen) {
        srStatus.textContent = message;
      }
    }, 400);
  }

  const detailModal = new DetailModal({
    dialog: detailDialog,
    detailBodyEl: detailBody,
    metaColumnEl: detailMetaColumn,
    titleEl: detailTitle,
    kindBadgeEl: detailKindBadge,
    locateBtn: detailLocateBtn,
    suiteSparseLink: detailSuiteSparseLink,
    closeBtn: detailCloseBtn,
    viewerStage,
    viewerLoading,
    viewerLoadingText,
    fullImg: detailFullImg,
    zoomInBtn: viewerZoomIn,
    zoomOutBtn: viewerZoomOut,
    zoomResetBtn: viewerZoomReset,
    zoomReadoutEl: viewerZoomReadout,
    metaGridEl: detailMetaGrid,
    similarListEl: detailSimilarList,
    onSelectSimilar: (matrix) => {
      openMatrixModal(matrix);
    },
    onLocateOnMap: (matrix) => {
      currentMatrixId = null;
      document.title = BASE_DOCUMENT_TITLE;
      setFiltersOpen(false);
      // Clear conflicting filters when locating a visually similar matrix outside the active filter.
      if (!matchesFilter(matrix, filterState)) {
        clearFilters(true);
      }
      applyView("map", true);
      writeHash({ view: "map", matrixId: null });
      canvasMap.locateMatrix(matrix.id);
    },
    onUserClose: () => {
      currentMatrixId = null;
      document.title = BASE_DOCUMENT_TITLE;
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
    hoverPropsEl: hoverPreviewProps,
    zoomReadoutEl: zoomReadout,
    zoomInBtn: mapZoomIn,
    zoomOutBtn: mapZoomOut,
    zoomResetBtn: mapZoomReset,
    emptyEl: mapEmpty,
    isModalOpen: () => detailModal.isOpen,
    initialActive: currentView !== "cards",
    onSelectMatrix: (matrix) => {
      openMatrixModal(matrix);
    },
    onInteract: () => {
      if (filtersOpen) {
        setFiltersOpen(false);
      }
    },
  });

  const catalogView = new CatalogView({
    sectionEl: cardsSection,
    toolbarEl: cardsToolbar,
    gridEl: cardsGrid,
    emptyEl: cardsEmpty,
    onSelectMatrix: (matrix) => {
      openMatrixModal(matrix);
    },
  });

  function openMatrixModal(matrix: CatalogMatrix): void {
    if (filtersOpen) {
      setFiltersOpen(false);
    }
    canvasMap.clearHover();
    currentMatrixId = matrix.id;
    document.title = `${matrix.id} — ${BASE_DOCUMENT_TITLE}`;
    detailModal.open(matrix);
    writeHash({ view: currentView, matrixId: matrix.id });
  }

  function syncMapMatchedIds(): void {
    const matchedIds = new Set<string>();
    for (let i = 0; i < cachedFiltered.length; i += 1) {
      matchedIds.add(cachedFiltered[i].id);
    }
    canvasMap.setMatchedIds(matchedIds);
    mapDataDirty = false;
  }

  function syncCardsMatrices(): void {
    sortMatrices(cachedFiltered, filterState.sort);
    catalogView.setMatrices(cachedFiltered);
    cardsDataDirty = false;
  }

  function applyView(view: ViewMode, animateMap: boolean): void {
    currentView = view;
    const tablistOverflows = viewTablist.scrollWidth > viewTablist.clientWidth;
    for (const tab of viewTabs) {
      const active = tab.dataset.view === view;
      tab.setAttribute("aria-selected", active ? "true" : "false");
      tab.toggleAttribute("focusgroupstart", active);
      if (!supportsFocusgroup) {
        tab.tabIndex = active ? 0 : -1;
      }
      if (active && tablistOverflows) {
        tab.scrollIntoView({ block: "nearest", inline: "nearest", container: "nearest" } as ScrollIntoViewOptions);
      }
    }

    const isCards = view === "cards";
    appShell.classList.toggle("is-map-view", !isCards);
    mapSection.hidden = isCards;
    if (!isCards) {
      mapSection.setAttribute("aria-labelledby", view === "grid" ? "tab-grid" : "tab-map");
      mapCanvas.setAttribute(
        "aria-label",
        view === "grid" ? "SuiteSparse matrix similarity grid" : "SuiteSparse matrix similarity map",
      );
      mapZoomControls.setAttribute(
        "aria-label",
        view === "grid" ? "Grid zoom controls" : "Map zoom controls",
      );
      window.scrollTo({ top: 0, left: 0, behavior: "instant" });
      if (catalog && mapDataDirty) {
        syncMapMatchedIds();
      }
    } else if (catalog && cardsDataDirty) {
      syncCardsMatrices();
    }
    canvasMap.setActive(!isCards);
    catalogView.setActive(isCards);

    if (!isCards) {
      canvasMap.setLayoutMode(view === "grid" ? "grid" : "map", animateMap);
    }
  }

  function applyFilters(announce = false): void {
    updateFilterControls();
    if (!catalog) return;
    cachedFiltered = filterMatrices(catalog.matrices, filterState);
    if (currentView === "cards") {
      syncCardsMatrices();
      mapDataDirty = true;
    } else {
      syncMapMatchedIds();
      cardsDataDirty = true;
    }
    const total = catalog.matrices.length;
    countIndicator.textContent =
      cachedFiltered.length === total ? `${total} matrices` : `${cachedFiltered.length} / ${total}`;
    if (announce) {
      scheduleStatusAnnouncement(
        cachedFiltered.length === total
          ? `Showing all ${total} matrices`
          : `Showing ${cachedFiltered.length} of ${total} matrices`,
      );
    }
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
        canvasMap.clearHover();
        currentMatrixId = matrix.id;
        document.title = `${matrix.id} — ${BASE_DOCUMENT_TITLE}`;
        detailModal.open(matrix);
        return;
      }
    }

    currentMatrixId = null;
    document.title = BASE_DOCUMENT_TITLE;
    detailModal.closeSilently();
  }

  // Apply initial view state before fetching so inactive Cards panel stays hidden
  applyView(currentView, false);

  for (const tab of viewTabs) {
    tab.addEventListener("click", () => {
      const next = tab.dataset.view ?? "";
      if (!isValidView(next) || next === currentView) return;
      applyView(next, true);
      writeHash({ view: next, matrixId: currentMatrixId });
    });
  }

  // Roving-tabindex keyboard fallbacks when native focusgroup is unavailable
  if (!supportsFocusgroup) {
    setupToolbarFallback(mapZoomControls);
    setupToolbarFallback(viewerZoomControls);
    viewTablist.addEventListener("keydown", (e) => {
      const target = e.target;
      if (!(target instanceof HTMLButtonElement)) return;
      const idx = viewTabs.indexOf(target);
      if (idx === -1) return;

      const rtl = getComputedStyle(viewTablist).direction === "rtl";
      let nextIdx = -1;
      if (e.key === "ArrowRight") {
        nextIdx = (idx + (rtl ? -1 : 1) + viewTabs.length) % viewTabs.length;
      } else if (e.key === "ArrowLeft") {
        nextIdx = (idx + (rtl ? 1 : -1) + viewTabs.length) % viewTabs.length;
      } else if (e.key === "Home") {
        nextIdx = 0;
      } else if (e.key === "End") {
        nextIdx = viewTabs.length - 1;
      } else {
        return;
      }

      e.preventDefault();
      viewTabs[nextIdx].focus();
    });
  }

  searchInput.addEventListener("input", () => {
    filterState.query = searchInput.value;
    applyFilters(true);
  });

  kindSelect.addEventListener("change", () => {
    filterState.kind = kindSelect.value;
    applyFilters(true);
  });

  groupSelect.addEventListener("change", () => {
    filterState.group = groupSelect.value;
    applyFilters(true);
  });

  sortSelect.addEventListener("change", () => {
    if (isValidSort(sortSelect.value)) {
      filterState.sort = sortSelect.value;
      if (currentView === "cards" && catalog) {
        syncCardsMatrices();
      } else {
        cardsDataDirty = true;
      }
    }
  });

  clearFiltersBtn.addEventListener("click", () => clearFilters(true));
  mapEmptyClearBtn.addEventListener("click", () => clearFilters(true));
  cardsEmptyClearBtn.addEventListener("click", () => clearFilters(true));

  filtersToggleBtn.addEventListener("click", () => {
    setFiltersOpen(!filtersOpen);
  });

  document.addEventListener("pointerdown", (e) => {
    if (!filtersOpen) return;
    const target = e.target;
    if (target instanceof Node && !topHeader.contains(target)) {
      setFiltersOpen(false);
    }
  });

  const compactMedia = window.matchMedia("(max-width: 768px), (max-height: 500px)");
  compactMedia.addEventListener("change", (e) => {
    if (!e.matches && filtersOpen) {
      setFiltersOpen(false);
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && filtersOpen && !detailModal.isOpen) {
      setFiltersOpen(false);
      filtersToggleBtn.focus();
    }
  });

  window.addEventListener("hashchange", () => {
    if (!catalog) return;
    syncRouteFromHash(true);
  });

  try {
    // Strictly 2 parallel initial requests: catalog.json and lightweight atlas_32.webp
    // (higher-resolution atlas_64.webp / atlas_128.webp tiers load on demand).
    const preloadedAtlas32Promise = SpriteAtlas.loadTierImage(assetUrl("images/atlas_32.webp")).catch(
      () => null,
    );
    const catalogPromise = fetch(assetUrl("data/catalog.json")).then(async (resp) => {
      if (!resp.ok) {
        throw new Error(`Failed to fetch catalog.json (HTTP ${resp.status})`);
      }
      return (await resp.json()) as CatalogData;
    });
    const [loadedCatalog, preloadedAtlas32] = await Promise.all([
      catalogPromise,
      preloadedAtlas32Promise,
    ]);
    const atlas = await SpriteAtlas.load(loadedCatalog.atlas, preloadedAtlas32);

    catalog = loadedCatalog;
    prepareCatalogIndex(loadedCatalog.matrices);
    matrixById.clear();
    for (const m of loadedCatalog.matrices) {
      matrixById.set(m.id, m);
    }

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
