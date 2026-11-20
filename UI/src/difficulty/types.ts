/** Types for UI/public/difficulty.json (schema_version 1). */

export type AxisBetter = "higher" | "lower" | "near_zero" | string;

export type AxisSpec = {
  label: string;
  unit?: string;
  better?: AxisBetter;
};

export type DifficultyDefaults = {
  x: string;
  y: string;
  /** Feature key for continuous color, or ``"tier"`` for categorical. */
  color?: string;
};

export type DifficultySample = {
  id: string;
  model: string;
  data_generation?: "source_count" | "snr";
  tier: string;
  n_interferers: number | string;
  snr_tier?: string;
  features: Record<string, number>;
  embedding: number[] | null;
};

export type DifficultyCluster = {
  id: string;
  model: string;
  n: number;
  means: Record<string, number>;
};

export type DifficultyViewMode = "error" | "metrics";

/** Residual-error layout under Error map (precomputed coords). */
export type ErrorProjection = "pca" | "umap8" | "umap15";

export type ProjectionMeta = {
  x: string;
  y: string;
  fit?: string;
  n_neighbors?: number;
  min_dist?: number;
  metric?: string;
  seed?: number;
};

export type DifficultyEmbeddingMeta = {
  available: boolean;
  dim: number | null;
  model_id: string | null;
  /** Default Error-map view (compat); prefer ``projections``. */
  projection?: string | null;
  fit?: string | null;
  projections?: Partial<Record<ErrorProjection, ProjectionMeta>>;
};

export type DifficultyCatalog = {
  schema_version: number;
  generated_at: string | null;
  cutoff_hz: number;
  defaults: DifficultyDefaults;
  axes: Record<string, AxisSpec>;
  embedding: DifficultyEmbeddingMeta;
  samples: DifficultySample[];
  clusters: DifficultyCluster[];
};
