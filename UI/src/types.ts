export type SourceCountTier = "sparse" | "moderate" | "dense" | string;

export type LabeledSource = {
  file: string;
  labels: string[];
};

export type StemKey = "mix" | "voice_est" | "background_est" | "anonymized";

export type StemPaths = {
  wav: string;
  spec: string;
};

export type CatalogModel = {
  id: string;
  label: string;
  train_set: string;
};

export type CatalogItem = {
  id: string;
  model?: string;
  tier: SourceCountTier;
  n_interferers: number;
  snr_tier: string;
  original: string;
  anonymized: string;
  stems?: Partial<Record<StemKey, StemPaths>>;
  background: LabeledSource;
  interferers: LabeledSource[];
};

export type VoiceItem = {
  id: string;
  original: string;
  anonymized: string;
  transcript: string;
  speaker_id: string;
};

export type Catalog = {
  generated_at: string | null;
  blur_mode: string | null;
  models?: CatalogModel[];
  items: CatalogItem[];
  voices?: VoiceItem[];
};
