import type { CatalogModel, DataGeneration } from "../types";

export type { DataGeneration };

export type TierFilterId = "all" | string;

export type TierFilterOption = { id: TierFilterId; label: string };

export const DATA_GENERATION_FILTERS: { id: DataGeneration; label: string }[] = [
  { id: "source_count", label: "Source count" },
  { id: "snr", label: "SNR" },
];

export const SOURCE_COUNT_TIER_FILTERS: TierFilterOption[] = [
  { id: "all", label: "All" },
  { id: "sparse", label: "Sparse (1 interferer)" },
  { id: "moderate", label: "Moderate (3)" },
  { id: "dense", label: "Dense (6)" },
];

export const SNR_TIER_FILTERS: TierFilterOption[] = [
  { id: "all", label: "All" },
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

/**
 * Shared three-stop palette for both data-generation axes (maps + badges).
 * Order aligns filter rows: sparse/low → moderate/medium → dense/high.
 */
export const TIER_PALETTE = {
  stop1: "#67a9cf",
  stop2: "#f7f7f7",
  stop3: "#ef8a62",
} as const;

export const TIER_COLORS: Record<string, string> = {
  sparse: TIER_PALETTE.stop1,
  moderate: TIER_PALETTE.stop2,
  dense: TIER_PALETTE.stop3,
  low: TIER_PALETTE.stop1,
  medium: TIER_PALETTE.stop2,
  high: TIER_PALETTE.stop3,
};

export const TIER_LEGEND: { id: string; label: string }[] = [
  { id: "sparse", label: "Sparse" },
  { id: "moderate", label: "Moderate" },
  { id: "dense", label: "Dense" },
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

export function tierFiltersFor(
  dataGeneration: DataGeneration = "source_count",
): TierFilterOption[] {
  return dataGeneration === "snr" ? SNR_TIER_FILTERS : SOURCE_COUNT_TIER_FILTERS;
}

/** Prefer source_count when present; else first available; else source_count. */
export function defaultDataGeneration(
  values: Iterable<DataGeneration | undefined | null>,
): DataGeneration {
  const present = new Set(
    [...values].filter((v): v is DataGeneration => v === "source_count" || v === "snr"),
  );
  if (present.has("source_count")) return "source_count";
  if (present.has("snr")) return "snr";
  return "source_count";
}

export function inferDataGenerationFromTier(tier: string): DataGeneration {
  if (tier === "low" || tier === "medium" || tier === "high") return "snr";
  return "source_count";
}

/** Resolve data-generation method from catalog fields. */
export function resolveDataGeneration(fields: {
  data_generation?: string | null;
  tier?: string | null;
}): DataGeneration {
  const explicit = fields.data_generation;
  if (explicit === "source_count" || explicit === "snr") return explicit;
  return inferDataGenerationFromTier(fields.tier ?? "");
}

/** Approved listening-chrome labels (override registry strings like “U-Net SNR (…)”). */
const KNOWN_MODEL_LABELS: Record<string, string> = {
  unet_snr: "SNR-trained U-Net",
  unet_sources: "Source-count-trained U-Net",
};

export const SEPARATOR_MODEL_HELPER =
  "This picks which trained separator’s exports you browse.";

export const DATA_GENERATION_HELPER =
  "Method of generation for the eval data shown.";

export const BLUR_MODE_LABELS: Record<string, string> = {
  cascade: "Cascade (low-pass → MFCC)",
  low_pass: "Low-pass only",
  mfcc: "MFCC only",
};

export function friendlyModelLabel(
  modelId: string | null | undefined,
  models?: CatalogModel[] | null,
): string | null {
  if (!modelId) return null;
  if (KNOWN_MODEL_LABELS[modelId]) return KNOWN_MODEL_LABELS[modelId];
  const fromCatalog = models?.find((m) => m.id === modelId)?.label;
  if (fromCatalog) return fromCatalog;
  return modelId;
}

export function modelPillLabel(model: CatalogModel): string {
  return KNOWN_MODEL_LABELS[model.id] ?? model.label ?? model.id;
}

export function blurModeLabel(mode: string | null | undefined): string | null {
  if (!mode) return null;
  return BLUR_MODE_LABELS[mode] ?? mode;
}

export function formatCatalogStatus(parts: {
  count: number;
  nounSingular?: string;
  nounPlural?: string;
  modelId?: string | null;
  models?: CatalogModel[] | null;
  blurMode?: string | null;
  extra?: string[];
}): string {
  const singular = parts.nounSingular ?? "mix";
  const plural = parts.nounPlural ?? "mixes";
  const countLabel = `${parts.count} ${parts.count === 1 ? singular : plural}`;
  const segments: string[] = [countLabel];
  const model = friendlyModelLabel(parts.modelId, parts.models);
  if (model) segments.push(model);
  if (parts.blurMode) segments.push(`blur: ${parts.blurMode}`);
  for (const extra of parts.extra ?? []) {
    if (extra) segments.push(extra);
  }
  return segments.join(" · ");
}
