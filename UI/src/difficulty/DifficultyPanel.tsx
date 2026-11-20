import { useEffect, useMemo, useState } from "react";
import MixCard from "../components/MixCard";
import {
  EXPERIMENT_FILTERS,
  inferExperimentFromTier,
  tierFiltersFor,
  type TierFilterId,
} from "../experimentFilters";
import { SharedPlayerProvider } from "../hooks/useSharedPlayer";
import type { CatalogItem, CatalogModel, Experiment } from "../types";
import {
  axisLabel,
  errorProjectionKeys,
  errorProjectionLabel,
  hasErrorMap,
  hasUmapMap,
  metricAxisKeys,
  numericAxisKeys,
  resolveDefaults,
} from "./axes";
import ScatterPlot from "./ScatterPlot";
import type {
  AxisSpec,
  DifficultyCatalog,
  DifficultySample,
  DifficultyViewMode,
  ErrorProjection,
} from "./types";

const EXPORT_COMMAND = `python scripts/evaluation/export_difficulty_catalog.py`;

const LASSO_MEAN_KEYS = ["voice_sdr", "voice_sir", "voice_sar"];

type Props = {
  catalogItems: CatalogItem[];
  models: CatalogModel[];
  modelFilter: string | null;
  onModelFilter: (id: string) => void;
  experiment: Experiment;
  onExperiment: (experiment: Experiment) => void;
  availableExperiments: { id: Experiment; label: string }[];
};

function sampleExperiment(sample: DifficultySample): Experiment {
  if (sample.experiment === "source_count" || sample.experiment === "snr") {
    return sample.experiment;
  }
  return inferExperimentFromTier(sample.tier);
}

function liveMeans(samples: DifficultySample[], keys: string[]): Record<string, number> {
  const out: Record<string, number> = {};
  for (const key of keys) {
    const vals = samples
      .map((s) => s.features[key])
      .filter((v): v is number => typeof v === "number" && !Number.isNaN(v));
    if (vals.length) out[key] = vals.reduce((a, b) => a + b, 0) / vals.length;
  }
  return out;
}

function sampleKey(sample: DifficultySample): string {
  return `${sample.model}:${sample.id}`;
}

function LassoMeanRow({
  label,
  count,
  means,
  axes,
}: {
  label: string;
  count: number;
  means: Record<string, number>;
  axes: Record<string, AxisSpec>;
}) {
  return (
    <div className="lasso-means-row" aria-label={`${label} means`}>
      <span className="lasso-means-label">{label}</span>
      <div className="metric-chip">
        <span className="metric-key">n</span>
        <span className="metric-val">{count}</span>
      </div>
      {count > 0
        ? LASSO_MEAN_KEYS.filter((key) => typeof means[key] === "number").map((key) => (
            <div key={key} className="metric-chip">
              <span className="metric-key">{axisLabel(axes, key)}</span>
              <span className="metric-val">{means[key].toFixed(1)}</span>
            </div>
          ))
        : null}
    </div>
  );
}

function findCatalogItem(
  catalogItems: CatalogItem[],
  sample: DifficultySample,
  modelFilter: string | null,
): CatalogItem | null {
  return (
    catalogItems.find(
      (item) => item.id === sample.id && (item.model ?? modelFilter) === sample.model,
    ) ?? null
  );
}

export default function DifficultyPanel({
  catalogItems,
  models,
  modelFilter,
  onModelFilter,
  experiment,
  onExperiment,
  availableExperiments,
}: Props) {
  const [difficulty, setDifficulty] = useState<DifficultyCatalog | null>(null);
  const [loadError, setLoadError] = useState(false);
  const [tierFilter, setTierFilter] = useState<TierFilterId>("all");
  const [viewMode, setViewMode] = useState<DifficultyViewMode>("error");
  const [errorProjection, setErrorProjection] = useState<ErrorProjection>("pca");
  const [metricsX, setMetricsX] = useState("voice_sdr");
  const [metricsY, setMetricsY] = useState("band_sdr_gap");
  const [selectedSamples, setSelectedSamples] = useState<DifficultySample[]>([]);
  const [focused, setFocused] = useState<DifficultySample | null>(null);

  const tierFilters = useMemo(() => tierFiltersFor(experiment), [experiment]);
  const experimentOptions =
    availableExperiments.length > 0 ? availableExperiments : EXPERIMENT_FILTERS;

  useEffect(() => {
    fetch("/difficulty.json")
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return (await response.json()) as DifficultyCatalog;
      })
      .then((data) => {
        setDifficulty(data);
        const keys = numericAxisKeys(data.axes ?? {});
        const defaults = resolveDefaults(data, keys);
        const errorReady = hasErrorMap(data);
        setViewMode(errorReady ? "error" : "metrics");
        setErrorProjection("pca");
        const metricKeys = metricAxisKeys(data.axes ?? {});
        const mx = metricKeys.includes("voice_sdr") ? "voice_sdr" : defaults.x;
        const my = metricKeys.includes("band_sdr_gap")
          ? "band_sdr_gap"
          : metricKeys.find((k) => k !== mx) ?? defaults.y;
        setMetricsX(mx);
        setMetricsY(my);
      })
      .catch(() => setLoadError(true));
  }, []);

  const clearSelection = () => {
    setSelectedSamples([]);
    setFocused(null);
  };

  useEffect(() => {
    clearSelection();
  }, [modelFilter, tierFilter, viewMode, errorProjection, experiment]);

  useEffect(() => {
    setTierFilter("all");
  }, [experiment]);

  const axisKeys = useMemo(
    () => numericAxisKeys(difficulty?.axes ?? {}),
    [difficulty],
  );

  const metricsKeys = useMemo(
    () => metricAxisKeys(difficulty?.axes ?? {}),
    [difficulty],
  );

  const errorReady = hasErrorMap(difficulty);
  const umap8Ready = hasUmapMap(difficulty, "umap8");
  const umap15Ready = hasUmapMap(difficulty, "umap15");

  const activeProjection: ErrorProjection =
    errorProjection === "umap8" && !umap8Ready
      ? "pca"
      : errorProjection === "umap15" && !umap15Ready
        ? "pca"
        : errorProjection;

  const { x: errX, y: errY } = errorProjectionKeys(activeProjection);
  const plotX = viewMode === "error" && errorReady ? errX : metricsX;
  const plotY = viewMode === "error" && errorReady ? errY : metricsY;
  /** Error map: tier is categorical (SDR color was a weak / messy signal on residual projections). */
  const colorKey = "tier";

  const filtered = useMemo(() => {
    let samples = difficulty?.samples ?? [];
    samples = samples.filter((s) => sampleExperiment(s) === experiment);
    if (modelFilter) samples = samples.filter((s) => s.model === modelFilter);
    if (tierFilter !== "all") samples = samples.filter((s) => s.tier === tierFilter);
    return samples;
  }, [difficulty, experiment, modelFilter, tierFilter]);

  const filteredClusters = useMemo(() => {
    let clusters = difficulty?.clusters ?? [];
    const allowedTiers = new Set(filtered.map((s) => s.tier));
    if (modelFilter) clusters = clusters.filter((c) => c.model === modelFilter);
    clusters = clusters.filter((c) => allowedTiers.has(c.id));
    if (tierFilter !== "all") clusters = clusters.filter((c) => c.id === tierFilter);
    return clusters;
  }, [difficulty, filtered, modelFilter, tierFilter]);

  const stripMeans = useMemo(() => {
    if (filteredClusters.length === 1) return filteredClusters[0].means;
    return liveMeans(filtered, [plotX, plotY, "voice_sdr", "voice_sir", "voice_sdr_low", "voice_sdr_high"]);
  }, [filtered, filteredClusters, plotX, plotY]);

  const selectedIds = useMemo(
    () => new Set(selectedSamples.map(sampleKey)),
    [selectedSamples],
  );

  const restSamples = useMemo(() => {
    if (!selectedSamples.length) return [];
    return filtered.filter((sample) => !selectedIds.has(sampleKey(sample)));
  }, [filtered, selectedIds, selectedSamples.length]);

  const selectionMeans = useMemo(
    () => liveMeans(selectedSamples, LASSO_MEAN_KEYS),
    [selectedSamples],
  );

  const restMeans = useMemo(
    () => liveMeans(restSamples, LASSO_MEAN_KEYS),
    [restSamples],
  );

  const focusedId = focused ? sampleKey(focused) : null;

  const focusedItem = useMemo(() => {
    if (!focused) return null;
    return findCatalogItem(catalogItems, focused, modelFilter);
  }, [catalogItems, focused, modelFilter]);

  const onSelectionChange = (samples: DifficultySample[]) => {
    setSelectedSamples(samples);
  };

  const onFocus = (sample: DifficultySample | null) => {
    setFocused(sample);
  };

  const loading = difficulty === null && !loadError;
  const empty = loadError || (difficulty !== null && difficulty.samples.length === 0);

  if (loading) {
    return <p className="count">Loading difficulty catalog…</p>;
  }

  if (empty) {
    return (
      <section className="empty">
        <h2>No difficulty catalog yet</h2>
        <p>
          Export metrics from UI samples and eval pairs (stems must already exist). Mixes stay
          listening-only — metrics live here.
        </p>
        <pre>
          <code>{EXPORT_COMMAND}</code>
        </pre>
        <p className="muted">Then refresh this page.</p>
      </section>
    );
  }

  return (
    <div className="difficulty-panel">
      <div className="difficulty-toolbar">
        {experimentOptions.length > 1 ? (
          <div className="filters" role="tablist" aria-label="Experiment">
            {experimentOptions.map((opt) => (
              <button
                key={opt.id}
                type="button"
                role="tab"
                aria-selected={experiment === opt.id}
                className={experiment === opt.id ? "filter active" : "filter"}
                onClick={() => onExperiment(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        ) : null}
        {models.length > 0 ? (
          <div className="filters" role="tablist" aria-label="Separator model">
            {models.map((model) => (
              <button
                key={model.id}
                type="button"
                role="tab"
                aria-selected={modelFilter === model.id}
                className={modelFilter === model.id ? "filter active" : "filter"}
                onClick={() => onModelFilter(model.id)}
                title={model.train_set ? `train_set: ${model.train_set}` : model.id}
              >
                {model.label}
              </button>
            ))}
          </div>
        ) : null}
        <div className="filters" role="tablist" aria-label="Tier">
          {tierFilters.map((option) => (
            <button
              key={option.id}
              type="button"
              role="tab"
              aria-selected={tierFilter === option.id}
              className={tierFilter === option.id ? "filter active" : "filter"}
              onClick={() => setTierFilter(option.id)}
            >
              {option.label}
            </button>
          ))}
        </div>
        {errorReady ? (
          <div className="filters" role="tablist" aria-label="Difficulty view">
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "error"}
              className={viewMode === "error" ? "filter active" : "filter"}
              onClick={() => setViewMode("error")}
            >
              Error map
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "metrics"}
              className={viewMode === "metrics" ? "filter active" : "filter"}
              onClick={() => setViewMode("metrics")}
            >
              Metrics
            </button>
          </div>
        ) : null}
        {viewMode === "error" && errorReady ? (
          <div className="filters" role="tablist" aria-label="Error projection">
            <button
              type="button"
              role="tab"
              aria-selected={activeProjection === "pca"}
              className={activeProjection === "pca" ? "filter active" : "filter"}
              onClick={() => setErrorProjection("pca")}
            >
              PCA
            </button>
            {umap8Ready ? (
              <button
                type="button"
                role="tab"
                aria-selected={activeProjection === "umap8"}
                className={activeProjection === "umap8" ? "filter active" : "filter"}
                onClick={() => setErrorProjection("umap8")}
              >
                UMAP-8
              </button>
            ) : null}
            {umap15Ready ? (
              <button
                type="button"
                role="tab"
                aria-selected={activeProjection === "umap15"}
                className={activeProjection === "umap15" ? "filter active" : "filter"}
                onClick={() => setErrorProjection("umap15")}
              >
                UMAP-15
              </button>
            ) : null}
          </div>
        ) : null}
        {viewMode === "metrics" || !errorReady ? (
          <div className="axis-selects">
            <label className="axis-field">
              X axis
              <select value={metricsX} onChange={(e) => setMetricsX(e.target.value)}>
                {(metricsKeys.length ? metricsKeys : axisKeys).map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(difficulty!.axes, key)}
                  </option>
                ))}
              </select>
            </label>
            <label className="axis-field">
              Y axis
              <select value={metricsY} onChange={(e) => setMetricsY(e.target.value)}>
                {(metricsKeys.length ? metricsKeys : axisKeys).map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(difficulty!.axes, key)}
                  </option>
                ))}
              </select>
            </label>
          </div>
        ) : (
          <p className="axis-locked muted">
            Axes locked to {errorProjectionLabel(activeProjection)} · color = tier
          </p>
        )}
        <p className="difficulty-fullscreen-link">
          <a href="/difficulty">Open fullscreen map →</a>
        </p>
      </div>

      <p className="count">
        {filtered.length} point{filtered.length === 1 ? "" : "s"}
        {selectedSamples.length > 0
          ? ` · ${selectedSamples.length} selected`
          : ""}
        {` · ${experiment === "snr" ? "SNR" : "source count"}`}
        {modelFilter ? ` · ${modelFilter}` : ""}
        {tierFilter !== "all" ? ` · ${tierFilter}` : ""}
        {viewMode === "error" && errorReady
          ? ` · error map (${activeProjection})`
          : " · metrics"}
        {difficulty?.cutoff_hz ? ` · cutoff ${difficulty.cutoff_hz} Hz` : ""}
      </p>

      <SharedPlayerProvider>
        <div className="difficulty-layout">
          <div className="difficulty-map">
            <ScatterPlot
              samples={filtered}
              clusters={filteredClusters}
              xKey={plotX}
              yKey={plotY}
              axes={difficulty!.axes}
              selectedIds={selectedIds}
              focusedId={focusedId}
              onSelectionChange={onSelectionChange}
              onFocus={onFocus}
              colorKey={colorKey}
              showCentroids={viewMode === "metrics" || !errorReady}
              showColorLegend={viewMode === "error" && errorReady}
            />
            <div className="metrics-strip" aria-label="Filter means">
              {Object.entries(stripMeans)
                .filter(([key]) =>
                  viewMode === "error" && errorReady
                    ? key === "voice_sdr" || key === plotX || key === plotY
                    : true,
                )
                .map(([key, value]) => (
                  <div key={key} className="metric-chip">
                    <span className="metric-key">{axisLabel(difficulty!.axes, key)}</span>
                    <span className="metric-val">{value.toFixed(2)}</span>
                  </div>
                ))}
              {!Object.keys(stripMeans).length ? (
                <span className="muted">No means for current filter</span>
              ) : null}
            </div>

            {selectedSamples.length > 0 ? (
              <div className="lasso-means" aria-label="Lasso means">
                <LassoMeanRow
                  label="Selection"
                  count={selectedSamples.length}
                  means={selectionMeans}
                  axes={difficulty!.axes}
                />
                <LassoMeanRow
                  label="Rest"
                  count={restSamples.length}
                  means={restMeans}
                  axes={difficulty!.axes}
                />
              </div>
            ) : null}

            {selectedSamples.length > 0 ? (
              <div
                className="mix-grid difficulty-selection-grid"
                aria-label="Selected mixes"
              >
                {selectedSamples.map((sample) => {
                  const item = findCatalogItem(catalogItems, sample, modelFilter);
                  const key = sampleKey(sample);
                  const isFocused = focusedId === key;
                  if (!item) {
                    return (
                      <section
                        key={key}
                        className={`empty difficulty-selection-missing${isFocused ? " focused" : ""}`}
                        onClick={() => setFocused(sample)}
                      >
                        <h2>{sample.id}</h2>
                        <p className="muted">
                          Metrics loaded, but this clip is missing from catalog.json — re-export UI
                          samples.
                        </p>
                      </section>
                    );
                  }
                  return (
                    <div
                      key={key}
                      className={`difficulty-selection-item${isFocused ? " focused" : ""}`}
                      onClick={() => setFocused(sample)}
                    >
                      <MixCard item={item} />
                    </div>
                  );
                })}
              </div>
            ) : null}
          </div>

          <aside className="difficulty-detail">
            {focused && focusedItem ? (
              <MixCard item={focusedItem} />
            ) : focused && !focusedItem ? (
              <section className="empty">
                <h2>{focused.id}</h2>
                <p className="muted">
                  Metrics loaded, but this clip is missing from catalog.json — re-export UI samples.
                </p>
              </section>
            ) : null}
          </aside>
        </div>
      </SharedPlayerProvider>
    </div>
  );
}
