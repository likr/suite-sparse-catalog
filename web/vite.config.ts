import { defineConfig } from "vite";

declare const process: {
  env: Record<string, string | undefined>;
};

function normalizeBasePath(raw: string | undefined): string {
  const trimmed = (raw ?? "/").trim();
  if (!trimmed) return "/";
  const withLeading = trimmed.startsWith("/") ? trimmed : `/${trimmed}`;
  return withLeading.endsWith("/") ? withLeading : `${withLeading}/`;
}

export default defineConfig(() => ({
  base: normalizeBasePath(process.env.BASE_PATH),
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "es2022",
  },
}));
