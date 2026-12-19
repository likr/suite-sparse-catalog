import type { CatalogAtlas } from "./types.ts";
import { assetUrl } from "./state.ts";

export interface AtlasTierSource {
  readonly image: CanvasImageSource;
  readonly tileSize: number;
  readonly cols: number;
}

export interface LoadedAtlasImage {
  readonly image: CanvasImageSource;
  readonly width: number;
  readonly height: number;
}

function closeIfBitmap(source: CanvasImageSource): void {
  if (typeof ImageBitmap !== "undefined" && source instanceof ImageBitmap) {
    source.close();
  }
}

const ATLAS_PATTERN = /^(.*\/)?atlas_\d+\.webp(\?.*)?$/i;

function deriveSiblingAtlasUrl(baseUrl: string, tileSize: number): string | null {
  if (!ATLAS_PATTERN.test(baseUrl)) {
    return null;
  }
  return baseUrl.replace(/atlas_\d+\.webp/i, `atlas_${tileSize}.webp`);
}

export class SpriteAtlas {
  private readonly meta: CatalogAtlas;
  private readonly tiers = new Map<number, AtlasTierSource>();
  private readonly loadingTiers = new Set<number>();
  private readonly failedTiers = new Set<number>();
  private readonly upgradeListeners = new Set<() => void>();
  private readonly hasFastInitialTier: boolean;
  private sortedTierSizes: number[] = [];

  private constructor(meta: CatalogAtlas, initialTier: AtlasTierSource, hasFastInitialTier: boolean) {
    this.meta = meta;
    this.hasFastInitialTier = hasFastInitialTier;
    this.registerTier(initialTier.tileSize, initialTier);
  }

  static async loadImage(url: string): Promise<HTMLImageElement> {
    const img = new Image();
    img.decoding = "async";
    img.src = url;
    await new Promise<void>((resolve, reject) => {
      img.addEventListener("load", () => resolve(), { once: true });
      img.addEventListener("error", () => reject(new Error(`Failed to load atlas: ${url}`)), {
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
    return img;
  }

  static async loadTierImage(url: string): Promise<LoadedAtlasImage> {
    if (typeof createImageBitmap === "function") {
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to load atlas: ${url} (HTTP ${resp.status})`);
      }
      const blob = await resp.blob();
      try {
        const bitmap = await createImageBitmap(blob);
        return { image: bitmap, width: bitmap.width, height: bitmap.height };
      } catch {
        // Fall back to HTMLImageElement if ImageBitmap decoding rejects this image.
      }
    }
    const img = await SpriteAtlas.loadImage(url);
    return { image: img, width: img.naturalWidth, height: img.naturalHeight };
  }

  static async load(
    meta: CatalogAtlas,
    preloaded32?: LoadedAtlasImage | HTMLImageElement | null,
  ): Promise<SpriteAtlas> {
    if (preloaded32) {
      const isHtmlImage = typeof HTMLImageElement !== "undefined" && preloaded32 instanceof HTMLImageElement;
      const loaded: LoadedAtlasImage = isHtmlImage
        ? { image: preloaded32, width: preloaded32.naturalWidth, height: preloaded32.naturalHeight }
        : (preloaded32 as LoadedAtlasImage);
      if (loaded.width === meta.cols * 32 && loaded.height === meta.rows * 32) {
        return new SpriteAtlas(
          meta,
          {
            image: loaded.image,
            tileSize: 32,
            cols: meta.cols,
          },
          true,
        );
      }
      closeIfBitmap(loaded.image);
    }

    const fullLoaded = await SpriteAtlas.loadTierImage(assetUrl(meta.url));
    const atlas = new SpriteAtlas(
      meta,
      {
        image: fullLoaded.image,
        tileSize: meta.tileSize,
        cols: meta.cols,
      },
      false,
    );
    // Single 32px fallback mipmap when only atlas_128.webp is deployed so zoomed-out views stay fast
    // without allocating an extra 47 MB 64px offscreen canvas.
    if (meta.tileSize > 32) {
      const c32 = document.createElement("canvas");
      c32.width = meta.cols * 32;
      c32.height = meta.rows * 32;
      const ctx32 = c32.getContext("2d", { alpha: false });
      if (ctx32) {
        ctx32.imageSmoothingEnabled = true;
        ctx32.imageSmoothingQuality = "high";
        ctx32.drawImage(fullLoaded.image, 0, 0, c32.width, c32.height);
        atlas.registerTier(32, { image: c32, tileSize: 32, cols: meta.cols });
      }
    }
    return atlas;
  }

  private registerTier(tileSize: number, source: AtlasTierSource): void {
    this.tiers.set(tileSize, source);
    this.sortedTierSizes = Array.from(this.tiers.keys()).sort((a, b) => a - b);
  }

  get isReady(): boolean {
    return this.sortedTierSizes.length > 0;
  }

  get cols(): number {
    return this.meta.cols;
  }

  onUpgrade(listener: () => void): () => void {
    this.upgradeListeners.add(listener);
    return () => {
      this.upgradeListeners.delete(listener);
    };
  }

  requestTier(targetTileSize: 64 | 128): void {
    if (this.tiers.has(targetTileSize) || this.loadingTiers.has(targetTileSize) || this.failedTiers.has(targetTileSize)) {
      return;
    }
    if (targetTileSize === 64 && !this.hasFastInitialTier) {
      return;
    }
    const url =
      targetTileSize === this.meta.tileSize
        ? assetUrl(this.meta.url)
        : deriveSiblingAtlasUrl(assetUrl(this.meta.url), targetTileSize);
    if (!url) {
      this.failedTiers.add(targetTileSize);
      return;
    }

    this.loadingTiers.add(targetTileSize);
    SpriteAtlas.loadTierImage(url)
      .then((loaded) => {
        this.loadingTiers.delete(targetTileSize);
        if (
          loaded.width !== this.meta.cols * targetTileSize ||
          loaded.height !== this.meta.rows * targetTileSize
        ) {
          closeIfBitmap(loaded.image);
          this.failedTiers.add(targetTileSize);
          if (targetTileSize === 128 && this.hasFastInitialTier) {
            this.requestTier(64);
          }
          return;
        }
        this.registerTier(targetTileSize, {
          image: loaded.image,
          tileSize: targetTileSize,
          cols: this.meta.cols,
        });
        for (const listener of this.upgradeListeners) {
          listener();
        }
      })
      .catch(() => {
        this.loadingTiers.delete(targetTileSize);
        this.failedTiers.add(targetTileSize);
        if (targetTileSize === 128 && this.hasFastInitialTier) {
          this.requestTier(64);
        }
      });
  }

  getSourceForSize(deviceTilePx: number, autoUpgrade = true): AtlasTierSource | null {
    if (this.sortedTierSizes.length === 0) return null;

    let desired = 32;
    if (deviceTilePx > 64) {
      desired = 128;
    } else if (deviceTilePx > 32) {
      desired = 64;
    }

    if (autoUpgrade) {
      if (desired === 64) {
        this.requestTier(64);
      } else if (desired === 128) {
        this.requestTier(this.failedTiers.has(128) ? 64 : 128);
      }
    }

    // Pick the smallest loaded tier >= desired, or fall back to the largest loaded tier.
    for (let i = 0; i < this.sortedTierSizes.length; i += 1) {
      const size = this.sortedTierSizes[i];
      if (size >= desired) {
        return this.tiers.get(size) ?? null;
      }
    }
    const highest = this.sortedTierSizes[this.sortedTierSizes.length - 1];
    return this.tiers.get(highest) ?? null;
  }

  drawTile(
    ctx: CanvasRenderingContext2D,
    atlasIndex: number,
    dx: number,
    dy: number,
    dw: number,
    dh: number,
    deviceTilePx = dw,
  ): void {
    const source = this.getSourceForSize(deviceTilePx, false);
    if (!source || atlasIndex < 0) return;
    const { image, tileSize, cols } = source;
    const col = atlasIndex % cols;
    const row = (atlasIndex / cols) | 0;
    ctx.drawImage(image, col * tileSize, row * tileSize, tileSize, tileSize, dx, dy, dw, dh);
  }
}
