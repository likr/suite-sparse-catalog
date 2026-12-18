# SuiteSparse Visual Catalog (`1M–10M nnz`)

Visual catalog and similarity map of square matrices from the SuiteSparse Matrix Collection with `1,000,000 <= nnz <= 10,000,000`.

## Architecture

- **Graph Preprocessing (`pipeline/ssstats.py`, `pipeline/mm_loader.py`)**: Streams `.tar.gz` / `.mtx` archives one matrix at a time, converts coordinate matrices into simple undirected graphs, extracts the largest connected component (LCC) in ascending vertex-ID order, and exports V1 binary edge lists (`work/tmp/<slug>.bin`) before immediately unlinking raw archives.
- **Layout Engine (`pipeline/run_catalog.py`)**: Invokes `/Users/likr/egraph-next/target/release/metal_ooc_bench` using **RN-tsNET** (Metal backend, in-core, Plan 3A settings, `--skip-eval`) and records coordinates (`work/coords/<slug>.npy`), telemetry (`work/telemetry/<slug>.json`), and ledger entries (`work/manifest.jsonl`).
- **Perceptual Renderer (`pipeline/renderer.py`)**: Self-contained Numba `@njit` 3-layer / `asinh` mid-rank CDF dark-mode (`#0b0f17`) renderer exporting `2048x2048` full (`web/public/images/full/<slug>.webp`) and `256x256` thumbnail (`web/public/images/thumbs/<slug>.webp`) WebP images directly from RAM.
- **Visual Map & Web UI (`pipeline/dinov2.py`, `pipeline/build_map.py`, `web/`)**: Computes 8-way dihedral ($D_4$) DINOv2 ViT-S/14 embeddings on Apple Silicon MPS, builds Top-8 cosine similarity links, UMAP + grid coordinates, and a `128x128` sprite atlas (`web/public/images/atlas_128.webp`), served via a Vite + TypeScript + Canvas 2D web interface.

## Usage

Run commands using the existing Python 3.12 environment at `/Users/likr/graph-drawing-experiments/.venv/bin/python`:

```bash
# 5-matrix pilot run
/Users/likr/graph-drawing-experiments/.venv/bin/python pipeline/run_catalog.py --pilot

# Resume full 330-matrix catalog run
/Users/likr/graph-drawing-experiments/.venv/bin/python pipeline/run_catalog.py --resume

# Build DINOv2 embeddings, UMAP/grid coordinates, sprite atlas, and catalog.json
/Users/likr/graph-drawing-experiments/.venv/bin/python pipeline/build_map.py
```
