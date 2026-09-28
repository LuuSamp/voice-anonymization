import { useEffect, useMemo, useState } from "react";
import type { SourceCountTier } from "../types";
import {
  axisLabel,
  errorProjectionKeys,
  hasErrorMap,
  hasUmapMap,
  metricAxisKeys,
  numericAxisKeys,
  resolveDefaults,
} from "./axes";
import ScatterPlot from "./ScatterPlot";
import type {
  DifficultyCatalog,
  DifficultySample,
  DifficultyViewMode,
  ErrorProjection,
} from "./types";

const TIER_FILTERS: { id: "all" | "sparse" | "moderate" | "dense"; label: string }[] = [
  { id: "all", label: "All" },
  { id: "sparse", label: "Sparse (1)" },
  { id: "moderate", label: "Moderate (3)" },
  { id: "dense", label: "Dense (6)" },
];

/** Large fixed canvas so data-space clusters map to more pixels (scroll if needed). */
const CANVAS_W = 2400;
const CANVAS_H = 1600;

export default function DifficultyFullscreenPage() {
  const [difficulty, setDifficulty] = useState<DifficultyCatalog | null>(null);
  const [loadError, setLoadError] = useState(false);
  const [modelFilter, setModelFilter] = useState<string | null>(null);
  const [tierFilter, setTierFilter] = useState<"all" | SourceCountTier>("all");
  const [viewMode, setViewMode] = useState<DifficultyViewMode>("error");
  const [errorProjection, setErrorProjection] = useState<ErrorProjection>("pca");
  const [metricsX, setMetricsX] = useState("voice_sdr");
  const [metricsY, setMetricsY] = useState("band_sdr_gap");
  const [selected, setSelected] = useState<DifficultySample | null>(null);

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
        const models = [...new Set((data.samples ?? []).map((s) => s.model))].sort();
        setModelFilter(models[0] ?? null);
      })
      .catch(() => setLoadError(true));
  }, []);

  const models = useMemo(() => {
    if (!difficulty) return [];
    return [...new Set(difficulty.samples.map((s) => s.model))].sort();
  }, [difficulty]);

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
  const colorKey = "tier";

  const filtered = useMemo(() => {
    let samples = difficulty?.samples ?? [];
    if (modelFilter) samples = samples.filter((s) => s.model === modelFilter);
    if (tierFilter !== "all") samples = samples.filter((s) => s.tier === tierFilter);
    return samples;
  }, [difficulty, modelFilter, tierFilter]);

  const filteredClusters = useMemo(() => {
    let clusters = difficulty?.clusters ?? [];
    if (modelFilter) clusters = clusters.filter((c) => c.model === modelFilter);
    if (tierFilter !== "all") clusters = clusters.filter((c) => c.id === tierFilter);
    return clusters;
  }, [difficulty, modelFilter, tierFilter]);

  if (loadError || (difficulty !== null && difficulty.samples.length === 0)) {
    return (
      <div className="difficulty-fs">
        <p className="count">
          No difficulty catalog.{" "}
          <a href="/">Back</a>
        </p>
      </div>
    );
  }

  if (!difficulty) {
    return (
      <div className="difficulty-fs">
        <p className="count">Loading…</p>
      </div>
    );
  }

  return (
    <div className="difficulty-fs">
      <header className="difficulty-fs-bar">
        <a className="difficulty-fs-back" href="/">
          ← Listener
        </a>
        <div className="filters" role="tablist" aria-label="Separator model">
          {models.map((id) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={modelFilter === id}
              className={modelFilter === id ? "filter active" : "filter"}
              onClick={() => setModelFilter(id)}
            >
              {id}
            </button>
          ))}
        </div>
        <div className="filters" role="tablist" aria-label="Source-count tier">
          {TIER_FILTERS.map((option) => (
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
              X
              <select value={metricsX} onChange={(e) => setMetricsX(e.target.value)}>
                {(metricsKeys.length ? metricsKeys : axisKeys).map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(difficulty.axes, key)}
                  </option>
                ))}
              </select>
            </label>
            <label className="axis-field">
              Y
              <select value={metricsY} onChange={(e) => setMetricsY(e.target.value)}>
                {(metricsKeys.length ? metricsKeys : axisKeys).map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(difficulty.axes, key)}
                  </option>
                ))}
              </select>
            </label>
          </div>
        ) : null}
        <p className="count difficulty-fs-count">
          {filtered.length} pts · {CANVAS_W}×{CANVAS_H}
          {modelFilter ? ` · ${modelFilter}` : ""}
          {viewMode === "error" && errorReady ? ` · ${activeProjection}` : ""}
        </p>
      </header>

      <div className="difficulty-fs-scroll">
        <ScatterPlot
          samples={filtered}
          clusters={filteredClusters}
          xKey={plotX}
          yKey={plotY}
          axes={difficulty.axes}
          selectedIds={
            selected ? new Set([`${selected.model}:${selected.id}`]) : new Set()
          }
          focusedId={selected ? `${selected.model}:${selected.id}` : null}
          onSelectionChange={(samples) => setSelected(samples[0] ?? null)}
          onFocus={setSelected}
          enableMarquee={false}
          colorKey={colorKey}
          showCentroids={viewMode === "metrics" || !errorReady}
          showColorLegend={viewMode === "error" && errorReady}
          width={CANVAS_W}
          height={CANVAS_H}
          pointRadius={7}
          activePointRadius={10}
          fixedPixelSize
        />
      </div>
    </div>
  );
}
