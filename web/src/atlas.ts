import type { CatalogAtlas } from "./types.ts";
import { assetUrl } from "./state.ts";

export class SpriteAtlas {
  private readonly image: HTMLImageElement;
  private readonly meta: CatalogAtlas;
  private ready = false;

  private constructor(image: HTMLImageElement, meta: CatalogAtlas) {
    this.image = image;
    this.meta = meta;
    this.ready = true;
  }

  static async load(meta: CatalogAtlas): Promise<SpriteAtlas> {
    const img = new Image();
    img.decoding = "async";
    img.src = assetUrl(meta.url);
    await new Promise<void>((resolve, reject) => {
      img.addEventListener("load", () => resolve(), { once: true });
      img.addEventListener("error", () => reject(new Error(`Failed to load atlas: ${meta.url}`)), {
        once: true,
      });
    });
    if (typeof img.decode === "function") {
      try {
        await img.decode();
      } catch {
        // Ignore decode rejection if image already loaded cleanly.
      }
    }
    return new SpriteAtlas(img, meta);
  }

  get isReady(): boolean {
    return this.ready;
  }

  drawTile(
    ctx: CanvasRenderingContext2D,
    atlasIndex: number,
    dx: number,
    dy: number,
    dw: number,
    dh: number,
  ): void {
    if (!this.ready || atlasIndex < 0) return;
    const { tileSize, cols } = this.meta;
    const col = atlasIndex % cols;
    const row = Math.floor(atlasIndex / cols);
    const sx = col * tileSize;
    const sy = row * tileSize;
    ctx.drawImage(this.image, sx, sy, tileSize, tileSize, dx, dy, dw, dh);
  }
}
