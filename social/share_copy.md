# SuiteSparse Visual Catalog — 2,849 グラフ拡大版 SNS シェア用文面・動画ガイド

公開 URL: `https://likr.github.io/suite-sparse-catalog/`

## 拡大アップデート実測サマリー（`330 → 2,849`）

検証元: 従来版 `eb607c4:web/public/data/catalog.json` / 拡大版 `web/public/data/catalog.json`・`work/manifest.jsonl`

| 指標 | 拡大前（`1M–10M nnz`・正方行列） | 拡大後（`≤100M` LCC エッジ） | 倍率・備考 |
|---|---:|---:|---|
| 収録グラフ数 | `330`（正方のみ） | **`2,849`**（正方 `2,171` + 二部グラフ `678`） | **約 `8.63×`**（候補 `2,872` 中、自己ループのみの `23` 件をスキップ / `failed=0`） |
| グループ数 | `81` | **`202`** | 約 `2.49×` |
| 問題種別（kind） | `48` | **`90`** | 約 `1.88×` |
| LCC 頂点数範囲 | `3,557`〜`2,686,802` | `2`〜**`64,912,184`**（`MAWI/mawi_201512020030`） | 最大 **約 `24.16×`** |
| LCC エッジ数範囲 | `131,224`〜`8,728,722` | `1`〜**`97,708,521`**（`VLSI/vas_stokes_4M`） | 最大 **約 `11.19×`** |
| 非ゼロ要素数（`nnz`） | `1,002,396`〜`9,895,422` | `1`〜**`182,082,942`**（`DIMACS10/kron_g500-logn21`） | 最大 約 `18.40×` |
| レイアウト実行 | Metal `DegTether` `InCore` `330` 件 | **`DegTether` `InCore` `2,832` 件 + `OOC Multilevel` `OutOfCore` `17` 件** | 合計レイアウト時間 約 `7.85` 時間（`totalMs` 計 `28,256.5 s`、うち最適化 `optMs` 計 `26,612.1 s` / `7.39 h`） |

その他の共通・追加仕様:
- レンダリング: Rust + `wgpu` による 3 層 / `asinh` mid-rank CDF ダークモード描画（`2048×2048` 詳細 / `256×256` サムネイル）
- 視覚的類似度・配置: DINOv2 ViT-S/14 の $D_4$ 対称性（8 通り）平均埋め込み（384 次元）から Top-8 類似リンク、UMAP マップ、および `linear_sum_assignment` による `54×53` 最適格子配置（`Grid` ビュー）を構築
- Web UI 高速化: マルチ階層 WebP スプライトアトラス（`atlas_32.webp` / `atlas_64.webp` / `atlas_128.webp`）、`ImageBitmap` デコード、ベースレイヤーのパン描画キャッシュ、および `Cards` ビューの差分・段階表示（`60` 件ずつ）

---

## 1. X (Twitter) 日本語・単発告知（拡大アップデート版）

### パターン A: 標準版（数値・規模訴求）
推奨添付: `social/walkthrough_2849.mp4`（または `social/sns_grid_pure.png`）

```text
SuiteSparse Visual Catalogを330個から2,849個（約8.6倍）へ拡大しました！
正方2,171＋二部グラフ678、1億エッジ以下を全可視化。最大規模は6,491万ノード・9,771万エッジに到達しています。
https://likr.github.io/suite-sparse-catalog/
```
（実測: 163 文字 / X ウェイト `203 / 280`）

### パターン B: ウォークスルー動画訴求版
推奨添付: `social/walkthrough_2849.mp4`

```text
330 → 2,849 グラフ！
SuiteSparse Matrix Collectionから1億エッジ以下の疎行列を全可視化し、DINOv2の視覚的類似度で並べたカタログを拡大しました。
Map / Grid / Cardsと2048px拡大ビューを動画でどうぞ。
https://likr.github.io/suite-sparse-catalog/
```
（実測: 179 文字 / X ウェイト `219 / 280`）

### パターン C: 技術フォーカス版
推奨添付: `social/walkthrough_2849.mp4`（または `social/sns_grid_pure.png`）

```text
SuiteSparse Visual Catalogを330→2,849個へ拡大しました。
・Metal 2階層計算：DegTether 2,832＋OOC Multilevel 17
・Rust/wgpu 3層CDF描画
・DINOv2 (D4)+UMAP+最適Grid
・atlas 32/64/128段階読込＆キャッシュ対応
https://likr.github.io/suite-sparse-catalog/
```
（実測: 210 文字 / X ウェイト `227 / 280`）

---

## 2. X (Twitter) 日本語・解説スレッド案（4 連投）

### 1/4: 拡大告知（`social/walkthrough_2849.mp4` を添付）

```text
SuiteSparse Visual Catalogを330個から2,849個（約8.6倍）へ拡大しました！
正方行列（1M–10M nnz）限定から、長方形行列の二部グラフ678個を含む「1億エッジ以下の全グラフ」対応へ。まずはウォークスルー動画をご覧ください。(1/4)
https://likr.github.io/suite-sparse-catalog/
```
（実測: 182 文字 / X ウェイト `241 / 280`）

### 2/4: ビフォー・アフター数値（`social/sns_grid_pure.png` を添付可）

```text
拡大のビフォー・アフター：
・行列数：330 → 2,849（正方2,171＋二部678）
・分類：81→202グループ / 48→90分野
・最大LCC頂点数：269万 → 6,491万（24.2倍 / MAWI）
・最大LCC辺数：873万 → 9,771万（11.2倍 / vas_stokes_4M）
自己ループのみの23件を除き失敗0件で完了。(2/4)
```
（実測: 182 文字 / X ウェイト `264 / 280`）

### 3/4: 計算・描画・埋め込みパイプライン

```text
パイプライン：
Apple Silicon Metal上で2階層実行（DegTether InCore 2,832＋OOC Multilevel 17）、Rust + wgpuの3層CDFレンダラーで2048px WebPを描画。
DINOv2 ViT-S/14（D4平均）でTop-8類似リンク・UMAP・54×53最適Gridを構築。(3/4)
```
（実測: 174 文字 / X ウェイト `221 / 280`）

### 4/4: Web UI 高速化と探索ガイド

```text
Web UIも2,849枚向けに最適化：
・atlas_32/64/128.webp段階読込
・パン描画キャッシュ＆Cards差分表示
検索欄で「bipartite」と打つと二部グラフ678個を即抽出でき、2048px拡大やLocate on Mapで探索できます！(4/4)
https://likr.github.io/suite-sparse-catalog/
```
（実測: 183 文字 / X ウェイト `225 / 280`）

---

## 3. X (Twitter) 英語アナウンス版

### パターン A: 標準版（網羅率・数値訴求）
推奨添付: `social/walkthrough_2849.mp4`（最小限の英語ラベルのみ）または `social/sns_grid_showcase.png` / `social/sns_grid_pure.png`

```text
Expanded SuiteSparse Visual Catalog from 330 to 2,849 graphs (98% of the entire collection)!
Covers <=100M-edge square (2,171) + bipartite (678) matrices, up to 64.9M nodes / 97.7M edges, across 202 groups & 90 kinds.
https://likr.github.io/suite-sparse-catalog/
```
（実測: 262 文字 / X ウェイト `241 / 280`）

### パターン B: 動画紹介版
推奨添付: `social/walkthrough_2849.mp4`（最小限の英語ラベルのみ・日英両対応）

```text
330 → 2,849 graphs (98% of SuiteSparse)!
Walkthrough of the expanded SuiteSparse Visual Catalog: <=100M-edge square & bipartite matrices (up to 64.9M nodes / 97.7M edges), DINOv2 + UMAP Map/Grid/Cards & 2048px zoom.
https://likr.github.io/suite-sparse-catalog/
```
（実測: 260 文字 / X ウェイト `240 / 280`）

### パターン C: 技術フォーカス版
推奨添付: `social/walkthrough_2849.mp4`

```text
SuiteSparse Visual Catalog: 2,849 graphs (98% of the collection, <=100M edges).
- Metal 2-tier layouts: DegTether (2,832) + OOC Multilevel (17)
- Rust/wgpu 3-layer CDF 2048px WebP
- DINOv2 (D4) + UMAP + 54×53 Grid
- Multi-tier atlas & cached pan
https://likr.github.io/suite-sparse-catalog/
```
（実測: 290 文字 / X ウェイト `269 / 280`）

### 英語解説スレッド案（4 連投）

#### 1/4（`social/walkthrough_2849.mp4` 添付）

```text
Expanded the SuiteSparse Visual Catalog from 330 to 2,849 sparse matrices, now covering 98% of the entire SuiteSparse Matrix Collection (2,849 / 2,904)!
Includes every <=100M-edge square & bipartite graph, up to 64.9M nodes and 97.7M edges. (1/4)
https://likr.github.io/suite-sparse-catalog/
```
（実測: 291 文字 / X ウェイト `270 / 280`）

#### 2/4（`social/sns_grid_pure.png` 添付可）

```text
Before -> After:
- Graphs: 330 -> 2,849 (98% of 2,904; 2,171 square + 678 bipartite)
- Coverage: 81 -> 202 groups, 48 -> 90 kinds
- Max LCC nodes: 2.69M -> 64.91M (24.2×, MAWI)
- Max LCC edges: 8.73M -> 97.71M (11.2×, vas_stokes_4M)
23 diagonal-only skipped, 0 failed. (2/4)
```
（実測: 274 文字 / X ウェイト `274 / 280`）

#### 3/4

```text
Pipeline:
- Two-tier Apple Silicon Metal layouts (~7.85h): DegTether in-core (2,832) + OOC Multilevel out-of-core (17)
- Rust + wgpu 3-layer dark-mode renderer (2048px WebP)
- D4-averaged DINOv2 ViT-S/14 -> Top-8 links, UMAP, and 54×53 optimal Grid. (3/4)
```
（実測: 255 文字 / X ウェイト `255 / 280`）

#### 4/4

```text
Web UI tuned for 2,849 graphs:
- Progressive atlas_32/64/128.webp loading via ImageBitmap
- Cached panning & incremental Cards view
Type "bipartite" to filter all 678 bipartite graphs, zoom into 2048px details, or click Locate on Map. (4/4)
https://likr.github.io/suite-sparse-catalog/
```
（実測: 285 文字 / X ウェイト `264 / 280`）

---

## 4. Bluesky 版（300 書記素以内）

### 日本語版
推奨添付: `social/walkthrough_2849.mp4` または `social/sns_grid_pure.png`

```text
SuiteSparse Visual Catalogの収録グラフを330個から2,849個（約8.6倍）へ拡大しました！

正方2,171＋二部グラフ678（202グループ・90分野）、1億エッジ以下を全可視化。最大規模は6,491万ノード・9,771万エッジです。
Map / Grid / Cardsや2048px拡大ビューで構造を比較できます。

https://likr.github.io/suite-sparse-catalog/
```
（実測: `221 / 300` 文字）

### 英語版
推奨添付: `social/walkthrough_2849.mp4`（最小限の英語ラベルのみ）または `social/sns_grid_showcase.png` / `social/sns_grid_pure.png`

```text
Expanded SuiteSparse Visual Catalog from 330 to 2,849 graphs (98% of the collection)!

Now 2,171 square + 678 bipartite matrices (<=100M edges) across 202 groups & 90 kinds, up to 64.9M nodes / 97.7M edges.
Metal · Rust/wgpu 2048px · DINOv2 + UMAP.

https://likr.github.io/suite-sparse-catalog/
```
（実測: `294 / 300` 文字）

---

## 5. LinkedIn / Mastodon 英語詳細版

推奨添付: `social/walkthrough_2849.mp4`（最小限の英語ラベルのみ・日英両対応）または `social/sns_grid_showcase.png` / `social/sns_grid_pure.png`

```text
I expanded the SuiteSparse Visual Catalog from 330 to 2,849 sparse matrices (8.6×), now covering 98% of the entire SuiteSparse Matrix Collection (2,849 of 2,904 matrices; every graph with <=100M undirected edges in its largest connected component).

What changed (330 -> 2,849):
• Coverage: 330 square (1M–10M nnz) -> 2,849 / 2,904 (98.1% of the collection: 2,171 square unipartite + 678 rectangular bipartite; 23 diagonal-only matrices skipped, 0 failed)
• Taxonomy: 81 -> 202 groups, 48 -> 90 problem kinds
• Max LCC vertices: 2.69M -> 64.91M (24.2×, MAWI/mawi_201512020030)
• Max LCC edges: 8.73M -> 97.71M (11.2×, VLSI/vas_stokes_4M)

Pipeline & Web UI upgrades:
• Two-tier deterministic Metal execution on Apple Silicon (~7.85 h total layout time): DegTether Cauchy in-core with Tarjan bridge-subtree reattachment and spatial refinement (2,832 matrices) + OOC Multilevel out-of-core (17 ultra-large-V matrices).
• Rust + wgpu 3-layer dark-mode renderer producing 2048×2048 full WebP views and 256×256 thumbnails with asinh mid-rank CDF scaling.
• D4-averaged DINOv2 ViT-S/14 embeddings powering Top-8 similarity links, a UMAP map, and an optimal 54×53 Grid layout via linear_sum_assignment.
• Progressive multi-tier WebP sprite atlases (atlas_32 / atlas_64 / atlas_128), cached base-layer panning, and incremental Cards rendering so all 2,849 matrices stay responsive in the browser.

Explore Map, Grid, and Cards — try filtering by "bipartite" or inspecting the 2048px zoom viewer:
https://likr.github.io/suite-sparse-catalog/

#DataVisualization #GraphDrawing #SparseMatrices #SuiteSparse #ScientificComputing #NetworkScience #RustLang #WebPerformance
```

---

## 6. 添付メディア（動画・静止画）ガイド & デプロイ後 OGP 確認手順

### 添付メディア一覧

| ファイル | 仕様・解像度 | サイズ | 用途・特徴 |
|---|---|---|---|
| `social/walkthrough_2849.mp4` | `1920×1080` / `30 fps` / `30.57 s`（`917` フレーム）/ H.264 High@4.1 `yuv420p` `+faststart` / 無音 | `16,170,738` bytes（`15.42 MiB`） | **第一推奨**（最小限の英語ラベルのみ・日英両対応）。冒頭 `0:00` から直接ライブの Map ビュー（Top-8 類似リンク）、ズーム＆パン、Map→Grid モーフ、Cards（nnz 降順 & `bipartite` 抽出）、`VLSI/vas_stokes_4M` 2048px 拡大、`MAWI/mawi_201512020030` OOC & `Locate on Map`（`100% → 1174%`）、ミニマルアウトロを収録。 |
| `social/sns_grid_pure.png` | `2400×1656`（`77×37`） | `3,061,739` bytes（`2.92 MiB`） | テキストなしの純粋な全 `2,849` 行列一覧ウォール。スレッド 2 投目や英語投稿・静止画重視投稿向け。 |
| `social/sns_grid_showcase.png` | `2400×1800`（`77×37`） | `3,184,748` bytes（`3.04 MiB`） | 英語タイトル・ピル・フッター付きのショーケース画像（Linux `Liberation Sans` / `Liberation Mono` フォント対応済・高視認性）。 |
| `web/public/images/ogp.png` | `1200×630`（`77×37`） | `649,221` bytes（`0.62 MiB`） | HTML の `og:image` / `twitter:image` 用（Linux フォント対応済で再生成済み。デプロイ反映後にカード表示を更新）。 |

### ウォークスルー動画チャプター構成（`social/walkthrough_2849.mp4`）

| 時間 | ラベル（英語・最小限） | 内容 |
|---|---|---|
| `0:00.0 – 0:04.0` | `Similarity Map` | 冒頭から直接ライブマップ表示、`DIMACS10/road_usa`・`MAWI/mawi_201512020030` ホバー（Top-8 類似リンク） |
| `0:04.0 – 0:08.3` | `Zoom & Pan` | `614%` 拡大とパン描画キャッシュ、クラスタ内ホバー |
| `0:08.3 – 0:13.7` | `Map → Grid` | `54×53` 最適格子配置へのアニメーション遷移・`714%` 拡大 |
| `0:13.7 – 0:18.7` | `Cards · Bipartite Filter` | 非ゼロ要素数降順ソート、`bipartite` 検索（`678 / 2849`）・スクロール |
| `0:18.7 – 0:23.6` | `2048px Detail · 97.7M Edges` | `VLSI/vas_stokes_4M` を `272%` 拡大・連続パン |
| `0:23.6 – 0:28.0` | `64.9M Nodes · Locate on Map` | `MAWI/mawi_201512020030` → `100%` 全景から `1174%` へズーム移動 |
| `0:28.0 – 0:30.6` | Outro | `2,849 Graphs · Up to 64.9M Nodes / 97.7M Edges`・公開 URL |

再生成コマンド（`web/dist` ビルド済みが前提）:
```bash
uv run --with playwright --with imageio-ffmpeg python pipeline/build_walkthrough.py
```

### 動画・OGP の投稿仕様チェック

- `social/walkthrough_2849.mp4` は H.264 High@4.1 `yuv420p` MP4（`+faststart`、`30.57 s`、`15.42 MiB`、音声トラックなし、最小限の英語ラベルのみ）です。X（上限 512 MB・2:20）、Bluesky（現行上限 3 分・100 MB 内）、LinkedIn、Mastodon での推奨形式に適合します。
- デプロイ後の OGP 確認:
  ```bash
  curl -sL https://likr.github.io/suite-sparse-catalog/ | grep -E 'og:|twitter:|canonical'
  curl -sI https://likr.github.io/suite-sparse-catalog/images/ogp.png | head -n 5
  ```
- X / LinkedIn / Facebook / Discord / Slack でのカードキャッシュ更新は、投稿下書き欄・LinkedIn Post Inspector・Facebook Sharing Debugger・テストチャンネルで確認できます。
