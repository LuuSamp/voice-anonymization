import type { DifficultySample } from "./types";

export type GalleryScope = "selection" | "rest" | "all";
export type GallerySampleMode = "spread" | "worst" | "best" | "active";
export type GalleryMode = "matrix" | "cards" | "stem";
export type StemFocus = "mix" | "voice_est" | "background_est" | "anonymized";

const DEFAULT_LIMIT = 24;

function sdrOf(sample: DifficultySample): number {
  const v = sample.features.voice_sdr;
  return typeof v === "number" && !Number.isNaN(v) ? v : Number.NEGATIVE_INFINITY;
}

function sampleKey(sample: DifficultySample): string {
  return `${sample.model}:${sample.id}`;
}

/** Evenly spaced subset preserving order. */
function spreadPick<T>(items: T[], limit: number): T[] {
  if (items.length <= limit) return items;
  if (limit <= 1) return items.slice(0, 1);
  const out: T[] = [];
  for (let i = 0; i < limit; i += 1) {
    const idx = Math.round((i * (items.length - 1)) / (limit - 1));
    out.push(items[idx]);
  }
  return out;
}

export function resolveGalleryPool(args: {
  scope: GalleryScope;
  filtered: DifficultySample[];
  selected: DifficultySample[];
  rest: DifficultySample[];
  hasBrush: boolean;
}): DifficultySample[] {
  const { scope, filtered, selected, rest, hasBrush } = args;
  if (scope === "all") return filtered;
  if (scope === "rest") return hasBrush ? rest : [];
  // selection
  if (hasBrush) return selected;
  return filtered;
}

export function sampleGalleryClips(args: {
  pool: DifficultySample[];
  mode: GallerySampleMode;
  limit?: number;
  activeId?: string | null;
}): DifficultySample[] {
  const { pool, mode, activeId = null } = args;
  const limit = args.limit ?? DEFAULT_LIMIT;
  if (!pool.length) return [];

  if (mode === "active") {
    if (!activeId) return pool.slice(0, 1);
    const hit = pool.find((s) => sampleKey(s) === activeId);
    return hit ? [hit] : pool.slice(0, 1);
  }

  if (mode === "worst") {
    return [...pool].sort((a, b) => sdrOf(a) - sdrOf(b)).slice(0, limit);
  }
  if (mode === "best") {
    return [...pool].sort((a, b) => sdrOf(b) - sdrOf(a)).slice(0, limit);
  }
  return spreadPick(pool, limit);
}

export { DEFAULT_LIMIT as GALLERY_DEFAULT_LIMIT };
