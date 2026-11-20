import type { Experiment } from "./types";

export type TierFilterId = "all" | string;

export type TierFilterOption = { id: TierFilterId; label: string };

export const EXPERIMENT_FILTERS: { id: Experiment; label: string }[] = [
  { id: "source_count", label: "Source count" },
  { id: "snr", label: "SNR" },
];

export const SOURCE_COUNT_TIER_FILTERS: TierFilterOption[] = [
  { id: "all", label: "All" },
  { id: "sparse", label: "Sparse (1)" },
  { id: "moderate", label: "Moderate (3)" },
  { id: "dense", label: "Dense (6)" },
];

export const SNR_TIER_FILTERS: TierFilterOption[] = [
  { id: "all", label: "All" },
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

export function tierFiltersFor(experiment: Experiment): TierFilterOption[] {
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
