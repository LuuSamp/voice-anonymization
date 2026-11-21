import type {
  AxisSpec,
  DifficultyCatalog,
  DifficultyDefaults,
  DifficultySample,
  ErrorProjection,
} from "./types";

/** Feature keys that belong to residual-error projections (not Metrics axes). */
const EMBEDDING_AXIS_KEYS = new Set([
  "emb_x",
  "emb_y",
  "umap8_x",
  "umap8_y",
  "umap15_x",
  "umap15_y",
]);

/** Padded [min, max] for axis domains (degenerate values expand by ±1). */
export function extent(values: number[], padRatio = 0.08): [number, number] {
  if (!values.length) return [0, 1];
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (lo === hi) {
    lo -= 1;
    hi += 1;
  }
  const pad = (hi - lo) * padRatio;
  return [lo - pad, hi + pad];
}

/**
 * Global metric domains over the full catalog (all models / tiers / generations).
 * Embedding keys are not included — callers only pass metric keys.
 */
export function metricDomains(
  samples: DifficultySample[],
  metricKeys: string[],
): Record<string, [number, number]> {
  const out: Record<string, [number, number]> = {};
  for (const key of metricKeys) {
    const vals: number[] = [];
    for (const sample of samples) {
      const v = sample.features[key];
      if (typeof v === "number" && !Number.isNaN(v)) vals.push(v);
    }
    if (vals.length) out[key] = extent(vals);
  }
  return out;
}

export function numericAxisKeys(axes: Record<string, AxisSpec>): string[] {
  return Object.keys(axes).sort((a, b) => a.localeCompare(b));
}

export function isEmbeddingAxis(key: string): boolean {
  return EMBEDDING_AXIS_KEYS.has(key);
}

export function metricAxisKeys(axes: Record<string, AxisSpec>): string[] {
  return numericAxisKeys(axes).filter((k) => !isEmbeddingAxis(k));
}

export function resolveDefaults(
  catalog: DifficultyCatalog | null,
  available: string[],
): DifficultyDefaults {
  const embeddingAvailable = catalog?.embedding?.available === true;
  const fallbackX =
    embeddingAvailable && available.includes("emb_x")
      ? "emb_x"
      : available.includes("voice_sdr")
        ? "voice_sdr"
        : (available[0] ?? "");
  const fallbackY =
    embeddingAvailable && available.includes("emb_y")
      ? "emb_y"
      : available.includes("band_sdr_gap")
        ? "band_sdr_gap"
        : (available.find((k) => k !== fallbackX) ?? fallbackX);
  const defaults = catalog?.defaults;
  const x = defaults?.x && available.includes(defaults.x) ? defaults.x : fallbackX;
  const y = defaults?.y && available.includes(defaults.y) ? defaults.y : fallbackY;
  const color = defaults?.color ?? "tier";
  return { x, y, color };
}

export function axisLabel(axes: Record<string, AxisSpec>, key: string): string {
  const spec = axes[key];
  if (!spec) return key;
  return spec.unit ? `${spec.label} (${spec.unit})` : spec.label;
}

export function hasErrorMap(catalog: DifficultyCatalog | null): boolean {
  if (!catalog?.embedding?.available) return false;
  const axes = catalog.axes ?? {};
  return "emb_x" in axes && "emb_y" in axes;
}

/** True when the catalog has axes (and ideally metadata) for a UMAP preset. */
export function hasUmapMap(
  catalog: DifficultyCatalog | null,
  id: "umap8" | "umap15",
): boolean {
  if (!catalog?.embedding?.available) return false;
  const axes = catalog.axes ?? {};
  if (id === "umap8") return "umap8_x" in axes && "umap8_y" in axes;
  return "umap15_x" in axes && "umap15_y" in axes;
}

export function errorProjectionKeys(proj: ErrorProjection): { x: string; y: string } {
  switch (proj) {
    case "umap8":
      return { x: "umap8_x", y: "umap8_y" };
    case "umap15":
      return { x: "umap15_x", y: "umap15_y" };
    default:
      return { x: "emb_x", y: "emb_y" };
  }
}

export function errorProjectionLabel(proj: ErrorProjection): string {
  switch (proj) {
    case "umap8":
      return "Error UMAP-8 1 / 2";
    case "umap15":
      return "Error UMAP-15 1 / 2";
    default:
      return "Error PC1 / PC2";
  }
}
