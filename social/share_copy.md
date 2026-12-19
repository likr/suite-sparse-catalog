# SuiteSparse Visual Catalog — SNS シェア用文面・画像ガイド

公開 URL: `https://likr.github.io/suite-sparse-catalog/`

掲載数値・仕様（`web/public/data/catalog.json` / `work/manifest.jsonl` 実測値準拠）:
- 対象: SuiteSparse Matrix Collection のうち最大連結成分（LCC）`1億`（`100,000,000`）無向エッジ以下の全グラフ `2,849` 個（正方行列の単純無向グラフ `2,171` 個 + 長方形行列の二部グラフ `678` 個；`nnz` `1`〜`182,082,942`；全 `2,872` 候補のうち自己ループのみの `23` 個をスキップ、`failed=0`）
- 分類数: `202` グループ / `90` 問題種別（kind）
- 最大連結成分（LCC）規模: `2`〜`64,912,184` ノード（最大約 `6,491万` ノード: `MAWI/mawi_201512020030`）、`1`〜`97,708,521` エッジ（最大約 `9,771万` エッジ: `VLSI/vas_stokes_4M`）
- レイアウト: Apple Silicon Metal 上の 2 階層明示ディスパッチ（Tier 1: `DegTether Cauchy` インコア + Tarjan 橋部分木再接続 + 空間リファインメント `2,832` 個 / Tier 2: `OOC Multilevel` アウトオブコア `17` 個）
- レンダリング: Rust + `wgpu` による 3 層 / `asinh` mid-rank CDF ダークモード描画（`2048×2048` 詳細 / `256×256` サムネイル）
- 視覚的類似度・配置: DINOv2 ViT-S/14 の $D_4$ 対称性（8 通り）平均埋め込み（384 次元）から Top-8 類似リンク、UMAP マップ、および `linear_sum_assignment` による最適格子配置（`Grid` ビュー）を構築

---

## 1. X (Twitter) 日本語・単発告知

### パターン A: 標準版（機能・全体紹介）
推奨添付画像: `social/sns_grid_showcase.png`

```text
SuiteSparse Matrix Collectionから1億エッジ以下の疎行列2,849個（正方2,171＋二部グラフ678）を全可視化し、見た目が似たネットワーク同士が並ぶビジュアルカタログを公開しました！
Map / Grid / Cardsと2048px拡大ビューで比較できます。
https://likr.github.io/suite-sparse-catalog/
```

### パターン B: ビジュアル訴求・短文版
推奨添付画像: `social/sns_grid_pure.png`

```text
最大9,771万エッジ・6,491万ノードまでの疎行列2,849個（202グループ・90分野）をグラフ描画し、DINOv2で視覚的類似度マップとGrid一覧に整理しました。
放射状・格子・メッシュ・二部グラフなど数理構造の造形美を探索できます。
https://likr.github.io/suite-sparse-catalog/
```

---

## 2. X (Twitter) 日本語・解説スレッド案（3連投）

### 1/3: 全体紹介（`social/sns_grid_showcase.png` を添付）

```text
SuiteSparse Matrix Collection（1億エッジ以下）の疎行列2,849個を全可視化し、見た目が似た順に並べた「SuiteSparse Visual Catalog」を公開しました！
202グループ・90分野・最大6,491万ノード/9,771万エッジのグラフ構造を一望できます。(1/3)
https://likr.github.io/suite-sparse-catalog/
```

### 2/3: パイプライン解説（必要に応じて Web 画面の Map ビュー等を添付可）

```text
仕組み：Apple Silicon Metalで2,832個をDegTether、超大規模17個をOOC Multilevelでレイアウトし、Rust + wgpuの3層CDFレンダラーで高精細描画。
DINOv2（D4平均）でUMAPマップと最適割り当てGridを生成し、類似上位8件をリンクしています。(2/3)
```

### 3/3: 楽しみ方・UIガイド（`social/sns_grid_pure.png` または詳細モーダル画像を添付可）

```text
楽しみ方：
・Map：似た形の行列がクラスタを作り、ホバーでTop-8類似リンクを表示
・Grid：全2,849行列の造形を一覧比較
・Cards：種別/グループ/二部グラフ検索や規模ソート
タイルをクリックすると2048×2048pxビューアで細部まで拡大できます！(3/3)
```

---

## 3. X (Twitter) / Bluesky 英語アナウンス版

推奨添付画像: `social/sns_grid_showcase.png`（またはリンクカード `ogp.png` のみ）

```text
SuiteSparse Visual Catalog: 2,849 sparse matrices (<=100M edges; 2,171 square + 678 bipartite, up to 64.9M nodes / 97.7M edges) laid out on Metal, rendered with Rust/wgpu, and arranged by DINOv2 + UMAP similarity across Map, Grid & Cards.
https://likr.github.io/suite-sparse-catalog/
```

---

## 4. Bluesky 日本語版

推奨添付画像: `social/sns_grid_showcase.png` または `social/sns_grid_pure.png`（リンクカードにも `ogp.png` が自動適用）

```text
SuiteSparse Matrix Collectionから1億エッジ以下の疎行列2,849個（正方2,171＋二部グラフ678、202グループ・90分野）を全可視化し、DINOv2の視覚的類似度で並べた図鑑「SuiteSparse Visual Catalog」を公開しました！

最大6,491万ノード・9,771万エッジまでMetalで計算し、Map / Grid / Cardsや2048px拡大ビューで構造を比較できます。

https://likr.github.io/suite-sparse-catalog/
```

---

## 5. LinkedIn / Mastodon 英語詳細版

推奨添付画像: `social/sns_grid_showcase.png`

```text
I expanded the SuiteSparse Visual Catalog — an interactive web atlas visualizing 2,849 sparse matrices with <=100M undirected edges (2,171 square unipartite + 678 rectangular bipartite graphs, spanning 202 groups and 90 problem kinds, up to 64.91M nodes and 97.71M edges in the largest connected component) from the SuiteSparse Matrix Collection.

How it works:
• Graph Layout: Two-tier deterministic execution on Apple Silicon Metal — DegTether Cauchy in-core with Tarjan bridge-subtree reattachment and spatial refinement (2,832 matrices) plus OOC Multilevel (17 ultra-large-V matrices).
• Rendering: A Rust + wgpu 3-layer dark-mode renderer generates 2048×2048 full-resolution views and 256×256 thumbnails with asinh mid-rank CDF scaling.
• Visual Similarity Organization: D4-averaged DINOv2 ViT-S/14 embeddings power Top-8 visually similar links, a UMAP similarity map, and an optimal assignment Grid view placing all 2,849 networks side by side.

Explore all three views (Map, Grid, Cards), filter by problem kind, group, or bipartite property, and inspect full 2048px structures in your browser:
https://likr.github.io/suite-sparse-catalog/

#DataVisualization #GraphDrawing #SparseMatrices #SuiteSparse #ScientificComputing #NetworkScience #RustLang
```

---

## 6. 添付画像使い分けガイド・デプロイ後 OGP 確認手順

### 画像使い分けガイド

| ファイル | 解像度 / 格子 | 用途・特徴 |
|---|---|---|
| `web/public/images/ogp.png` | `1200×630`（`77×37`） | HTML の `og:image` / `twitter:image` 用。URL シェア時のリンクカードで自動表示されます（614,285 bytes / 0.61 MB）。下部余白を確保しており X のドメイン表示と重なりません。 |
| `social/sns_grid_showcase.png` | `2400×1800`（`77×37`） | 投稿へ画像を直接添付する際の第一候補。タイトル・`2,849 Matrices / 202 Groups / 90 Kinds` ピル・URL・パイプラインフッターを含み、タイムライン上でひと目で内容が伝わります（3,109,415 bytes / 3.11 MB、X の 5 MB 上限未満）。 |
| `social/sns_grid_pure.png` | `2400×1656`（`77×37`） | テキストなしの純粋な全 2,849 行列一覧ウォール。画像そのものの造形美を強調したい投稿や、スレッドの 2・3 投目、Bluesky / Instagram 等のビジュアル重視投稿向け（3,061,739 bytes / 3.06 MB、X の 5 MB 上限未満）。 |

> **SNS 投稿時のヒント**: X でリンクカード（`ogp.png`）を大きく出したい場合は画像を添付せず URL のみを投稿し、タイムラインでの情報密度・解像度を最大化したい場合は `social/sns_grid_showcase.png` または `social/sns_grid_pure.png` を画像として直接添付してください。

### デプロイ後の OGP 確認手順

1. `main` ブランチへコミット・プッシュすると、`.github/workflows/deploy.yml` により GitHub Pages（`https://likr.github.io/suite-sparse-catalog/`）へ自動デプロイされます。
2. 公開 HTML にメタタグと画像が反映されているか `curl` で確認します:
   ```bash
   curl -sL https://likr.github.io/suite-sparse-catalog/ | grep -E 'og:|twitter:|canonical'
   curl -sI https://likr.github.io/suite-sparse-catalog/images/ogp.png | head -n 5
   ```
3. 各プラットフォームのカードプレビュー・キャッシュ確認:
   - **OpenGraph / 汎用確認**: `https://www.opengraph.xyz/` 等で `https://likr.github.io/suite-sparse-catalog/` を入力し、`1200×630` 画像・タイトル・説明文が取得できることを確認。
   - **X (Twitter)**: 投稿コンポーザー（下書き画面）に URL を貼り付けて `summary_large_image` カードのプレビューを確認（X の旧 Card Validator は画像プレビューを廃止しているため、実際の下書き欄での確認が確実です）。
   - **Facebook / LinkedIn**: Sharing Debugger（`https://developers.facebook.com/tools/debug/`）または LinkedIn Post Inspector（`https://www.linkedin.com/post-inspector/`）で URL をスクレイプしてキャッシュを更新。
   - **Discord / Slack**: 自分用のテストチャンネル等に URL を貼って埋め込みカードの表示を確認。
