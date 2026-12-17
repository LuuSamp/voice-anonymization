import type { CatalogItem } from "../types";
import type { AxisSpec, DifficultySample } from "./types";
import { axisLabel } from "./axes";

export const STAT_METRIC_KEYS = ["voice_sdr", "voice_sir", "voice_sar"] as const;
export type StatMetricKey = (typeof STAT_METRIC_KEYS)[number];

export type MeanRow = {
  key: StatMetricKey;
  label: string;
  global: number | null;
  sel: number | null;
  rest: number | null;
  delta: number | null;
};

export type TagStat = {
  tag: string;
  selPct: number;
  restPct: number;
  overallPct: number;
};

export type TierMix = { low: number; medium: number; high: number };

const SDR_HIST_MIN = -55;
const SDR_HIST_MAX = 20;
const SDR_HIST_BINS = 24;

function meanOf(samples: DifficultySample[], key: string): number | null {
  const vals = samples
    .map((s) => s.features[key])
    .filter((v): v is number => typeof v === "number" && !Number.isNaN(v));
  if (!vals.length) return null;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

export function liveMeans(samples: DifficultySample[], keys: string[]): Record<string, number> {
  const out: Record<string, number> = {};
  for (const key of keys) {
    const m = meanOf(samples, key);
    if (m !== null) out[key] = m;
  }
  return out;
}

export function summaryRows(
  globalSamples: DifficultySample[],
  selSamples: DifficultySample[],
  restSamples: DifficultySample[],
  axes: Record<string, AxisSpec>,
  hasBrush: boolean,
): MeanRow[] {
  return STAT_METRIC_KEYS.map((key) => {
    const global = meanOf(globalSamples, key);
    const sel = hasBrush ? meanOf(selSamples, key) : null;
    const rest = hasBrush ? meanOf(restSamples, key) : null;
    const delta = sel !== null && rest !== null ? sel - rest : null;
    return {
      key,
      label: axisLabel(axes, key),
      global,
      sel,
      rest,
      delta,
    };
  });
}

function histogram(values: number[], bins: number, min: number, max: number): number[] {
  const counts = Array.from({ length: bins }, () => 0);
  if (max <= min) return counts;
  const width = (max - min) / bins;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    let i = Math.floor((v - min) / width);
    if (i < 0) i = 0;
    if (i >= bins) i = bins - 1;
    counts[i] += 1;
  }
  return counts;
}

export function sdrHistograms(
  globalSamples: DifficultySample[],
  selSamples: DifficultySample[],
): { gHist: number[]; sHist: number[]; maxBin: number } {
  const gVals = globalSamples
    .map((s) => s.features.voice_sdr)
    .filter((v): v is number => typeof v === "number" && !Number.isNaN(v));
  const sVals = selSamples
    .map((s) => s.features.voice_sdr)
    .filter((v): v is number => typeof v === "number" && !Number.isNaN(v));
  const gHist = histogram(gVals, SDR_HIST_BINS, SDR_HIST_MIN, SDR_HIST_MAX);
  const sHist = histogram(sVals, SDR_HIST_BINS, SDR_HIST_MIN, SDR_HIST_MAX);
  const maxBin = Math.max(1, ...gHist, ...sHist);
  return { gHist, sHist, maxBin };
}

function normalizeTier(samples: DifficultySample[]): TierMix {
  const n = samples.length || 1;
  let low = 0;
  let medium = 0;
  let high = 0;
  for (const s of samples) {
    const t = s.tier;
    if (t === "low" || t === "sparse") low += 1;
    else if (t === "medium" || t === "moderate") medium += 1;
    else if (t === "high" || t === "dense") high += 1;
  }
  return {
    low: (low / n) * 100,
    medium: (medium / n) * 100,
    high: (high / n) * 100,
  };
}

export function tierMixes(
  selSamples: DifficultySample[],
  restSamples: DifficultySample[],
  globalSamples: DifficultySample[],
  hasBrush: boolean,
): { sel: TierMix; rest: TierMix } {
  return {
    sel: normalizeTier(hasBrush ? selSamples : globalSamples),
    rest: normalizeTier(hasBrush ? restSamples : []),
  };
}

function itemTags(item: CatalogItem | null | undefined): string[] {
  if (!item) return [];
  const raw = [
    ...(item.background?.labels ?? []),
    ...item.interferers.flatMap((s) => s.labels ?? []),
  ];
  return [...new Set(raw)];
}

export function topTagStats(
  globalSamples: DifficultySample[],
  selSamples: DifficultySample[],
  restSamples: DifficultySample[],
  findItem: (sample: DifficultySample) => CatalogItem | null,
  hasBrush: boolean,
  limit = 6,
): TagStat[] {
  const counts = new Map<string, { sel: number; rest: number; overall: number }>();

  const bump = (tag: string, bucket: "sel" | "rest" | "overall") => {
    const cur = counts.get(tag) ?? { sel: 0, rest: 0, overall: 0 };
    cur[bucket] += 1;
    counts.set(tag, cur);
  };

  for (const s of globalSamples) {
    for (const tag of itemTags(findItem(s))) bump(tag, "overall");
  }
  for (const s of selSamples) {
    for (const tag of itemTags(findItem(s))) bump(tag, "sel");
  }
  for (const s of restSamples) {
    for (const tag of itemTags(findItem(s))) bump(tag, "rest");
  }

  const selN = Math.max(1, hasBrush ? selSamples.length : globalSamples.length);
  const restN = Math.max(1, restSamples.length);
  const overallN = Math.max(1, globalSamples.length);

  const ranked = [...counts.entries()]
    .map(([tag, c]) => {
      const selPct = hasBrush ? (c.sel / selN) * 100 : (c.overall / overallN) * 100;
      const restPct = hasBrush ? (c.rest / restN) * 100 : 0;
      const overallPct = (c.overall / overallN) * 100;
      const enrichment = hasBrush ? selPct - restPct : overallPct;
      return { tag, selPct, restPct, overallPct, enrichment };
    })
    .sort((a, b) => b.enrichment - a.enrichment || b.selPct - a.selPct)
    .slice(0, limit);

  return ranked.map(({ tag, selPct, restPct, overallPct }) => ({
    tag,
    selPct,
    restPct,
    overallPct,
  }));
}

export { SDR_HIST_MIN, SDR_HIST_MAX };
