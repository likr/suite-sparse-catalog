# SuiteSparse Visual Catalog (`≤100M Edges`)

Visual catalog and similarity map of **`2,849`** matrices (`2,171` square unipartite + `678` rectangular bipartite; `202` groups, `90` problem kinds; `23` self-loop/degenerate matrices skipped out of `2,872` matched) from the SuiteSparse Matrix Collection with at most `100,000,000` undirected edges in their largest connected component (up to `64,912,184` LCC vertices and `97,708,521` LCC edges).

## Architecture

- **Graph Preprocessing (`pipeline/ssstats.py`, `pipeline/mm_loader.py`)**: Prefilters `work/cache/ssstats.csv` using `(1 - 0.5 * pattern_symmetry) * nnz <= 100M` (with a 5% prefilter margin before the exact post-LCC gate `e_lcc <= 100,000,000`), streams `.tar.gz` / `.mtx` archives one matrix at a time with chunked C-accelerated `pandas.read_csv` parsing, converts square matrices into simple undirected unipartite graphs and rectangular matrices (`nrows != ncols`) into simple undirected bipartite graphs (`N = nrows + ncols`), extracts the largest connected component (LCC) in ascending vertex-ID order, and exports V1 binary edge lists (`work/tmp/<slug>.bin`) before immediately unlinking raw archives.
- **Two-Tier Layout Engine (`pipeline/run_catalog.py`)**: Preflights memory via `estimate_deg_tether_peak_bytes(v_lcc, e_lcc, k2=32)` against an explicit `14.0 GiB` in-core ceiling on `kagu` (Apple M6, `24 GiB` unified memory) and dispatches deterministically with zero silent fallbacks:
  - **Tier 1 — `deg-tether-incore` (`2,832` matrices)**: Invokes `~/egraph-next/target/release/metal_ooc_bench` using **DegTether Cauchy** (Metal backend, `InCore`, `iters=2000`, `k2=32`, degree-normalized 1-hop tether `spring=0.18, q=2.0, coercive=0.04, lr_div=2.0`, post-layout Tarjan bridge-subtree reattachment `--bridge-reattach --bridge-stretch-ratio 2.5 --bridge-max-scale-span-frac 0.02`, 2-round `density-capped` spatial intruder refinement, `--skip-eval`).
  - **Tier 2 — `multilevel-ooc` (`17` large-$V$ matrices)**: Converts `work/tmp/<slug>.bin` to `egooc-varint` via `~/egraph-next/target/release/stream_mtx_to_ooc` and invokes `metal_ooc_bench` using **OOC Multilevel** (Metal backend, `OutOfCore`, `--repulsion-kernel cauchy --k2 32 --lr-divisor 2.0 --iters 120 --refine-rounds 2 --refine-fp-policy density-capped --refine-density-cap-mult 2.0 --ooc-refine-strategy streaming-16bpn --ooc-anchor-strategy disk-stream --skip-eval`).
  - Records coordinates (`work/coords/<slug>.npy`), telemetry (`work/telemetry/<slug>.json`), and ledger entries (`work/manifest.jsonl`).
- **Perceptual Renderer (`pipeline/renderer.py`, `egraph-next-render`)**: Invokes the Rust-native GPU (`wgpu`) 3-layer / `asinh` mid-rank CDF dark-mode (`#0b0f17`) renderer (`~/egraph-next/target/release/egraph_render`) directly on `.bin` + `.npy` files to export `2048x2048` full (`quality=60, method=6`, `web/public/images/full/<slug>.webp`) and `256x256` thumbnail (`web/public/images/thumbs/<slug>.webp`) WebP images atomically (with explicit `--render-backend cpu` / `--gpu-max-nodes` controls).
- **Visual Map & Web UI (`pipeline/dinov2.py`, `pipeline/build_map.py`, `web/`)**: Computes 8-way dihedral ($D_4$) DINOv2 ViT-S/14 embeddings on Apple Silicon MPS, builds Top-8 cosine similarity links, UMAP + `linear_sum_assignment` grid coordinates, and multi-tier WebP sprite atlases (`web/public/images/atlas_32.webp` at `1728x1696`, `web/public/images/atlas_64.webp` at `3456x3392`, and `web/public/images/atlas_128.webp` at `6912x6784`, all `54x53` grids), served via a Vite + TypeScript + Canvas 2D web interface (`web/public/data/catalog.json`) with progressive tier upgrades, `ImageBitmap` decoding, and cached base-layer panning.

## Measured Catalog & Asset Summary

- **Rendered matrices**: `2,849` (`2,171` square unipartite, `678` rectangular bipartite; `2,832` `DegTether` `InCore`, `17` `Multilevel` `OutOfCore`)
- **Skipped matrices**: `23` (`no edges after self-loop removal`; `0` failed)
- **Taxonomy**: `202` groups, `90` problem kinds
- **Scale range**: `nnz` `1`–`182,082,942`, LCC vertices `2`–`64,912,184` (`MAWI/mawi_201512020030`), LCC edges `1`–`97,708,521` (`VLSI/vas_stokes_4M`)
- **Generated assets**:
  - `web/public/data/catalog.json` (`5,165,391` bytes / `5.17 MB`)
  - `web/public/images/atlas_32.webp` (`1728x1696`, `54x53` grid, `537,230` bytes / `0.54 MB`)
  - `web/public/images/atlas_64.webp` (`3456x3392`, `54x53` grid, `1,733,868` bytes / `1.73 MB`)
  - `web/public/images/atlas_128.webp` (`6912x6784`, `54x53` grid, `6,488,488` bytes / `6.49 MB`)
  - `web/public/images/full/*.webp` (`2,849` images, `2048x2048`, `quality=60, method=6`, `789,868,922` bytes / `789.87 MB`, max `1,128,224` bytes)
  - `web/public/images/thumbs/*.webp` (`2,849` images, `256x256`, `24,513,454` bytes / `24.51 MB`)
  - `web/public/images/ogp.png` (`1200x630`, `77x37` grid, `649,221` bytes / `0.65 MB`)
  - `social/sns_grid_showcase.png` (`2400x1800`, `77x37` grid, `3,184,748` bytes / `3.18 MB`)
  - `social/sns_grid_pure.png` (`2400x1656`, `77x37` grid, `3,061,739` bytes / `3.06 MB`)
  - `social/walkthrough_2849.mp4` (`30.57 s`, `15.42 MiB` — live UI from frame 0, zero intro card or counter overlay, minimal 1-line English pill labels only)
  - `social/share_copy.md` (SNS share copy explicitly noting `98% of SuiteSparse` coverage on English posts)

## Usage

Run commands using the existing Python 3.12 environment at `~/graph-drawing-experiments/.venv/bin/python`:

```bash
# 5-matrix pilot run
~/graph-drawing-experiments/.venv/bin/python pipeline/run_catalog.py --pilot

# Resume full <=100M-edge catalog run sequentially
~/graph-drawing-experiments/.venv/bin/python pipeline/run_catalog.py --resume --order asc-nnz --min-free-gib 10.0 --bench-timeout-s 7200

# Build DINOv2 embeddings, UMAP/grid coordinates, sprite atlas, and catalog.json
~/graph-drawing-experiments/.venv/bin/python pipeline/build_map.py

# Generate grid-based OGP image (web/public/images/ogp.png) and SNS share images (social/)
~/graph-drawing-experiments/.venv/bin/python pipeline/build_social_assets.py

# Render the live-UI walkthrough video (social/walkthrough_2849.mp4; frame 0 live UI, minimal 1-line English pills)
~/graph-drawing-experiments/.venv/bin/python pipeline/build_walkthrough.py
```
