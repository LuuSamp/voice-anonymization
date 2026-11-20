import type { CatalogModel } from "../types";

/** Experiment ids aligned with wip/ui-experiment-catalog (dormant on main until catalogs expose both). */
export type Experiment = "source_count" | "snr";

export type TierFilterId = "all" | string;

export type TierFilterOption = { id: TierFilterId; label: string };

export const EXPERIMENT_FILTERS: { id: Experiment; label: string }[] = [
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

export function tierFiltersFor(experiment: Experiment = "source_count"): TierFilterOption[] {
  return experiment === "snr" ? SNR_TIER_FILTERS : SOURCE_COUNT_TIER_FILTERS;
}

/** Prefer source_count when present; else first available; else source_count. */
export function defaultExperiment(
  experiments: Iterable<Experiment | undefined | null>,
): Experiment {
  const present = new Set(
    [...experiments].filter((e): e is Experiment => e === "source_count" || e === "snr"),
  );
  if (present.has("source_count")) return "source_count";
  if (present.has("snr")) return "snr";
  return "source_count";
}

export function inferExperimentFromTier(tier: string): Experiment {
  if (tier === "low" || tier === "medium" || tier === "high") return "snr";
  return "source_count";
}

/** Approved listening-chrome labels (override registry strings like “U-Net SNR (…)”). */
const KNOWN_MODEL_LABELS: Record<string, string> = {
  unet_snr: "SNR-trained U-Net",
  unet_sources: "Source-count-trained U-Net",
};

export const SEPARATOR_MODEL_HELPER =
  "This picks which trained separator’s exports you browse — not a blur method.";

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
