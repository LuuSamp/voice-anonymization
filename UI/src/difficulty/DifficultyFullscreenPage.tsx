import { useEffect, useMemo, useState } from "react";
import CatalogFilterBar from "../components/filters/CatalogFilterBar";
import {
  defaultDataGeneration,
  DATA_GENERATION_FILTERS,
  friendlyModelLabel,
  resolveDataGeneration,
  type TierFilterId,
} from "../filters/catalogFilters";
import type { CatalogModel, DataGeneration } from "../types";
import {
  errorProjectionKeys,
  hasErrorMap,
  hasUmapMap,
  metricAxisKeys,
  metricDomains,
  numericAxisKeys,
  resolveDefaults,
} from "./axes";
import DifficultyViewControls from "./DifficultyViewControls";
import ScatterPlot from "./ScatterPlot";
import type {
  DifficultyCatalog,
  DifficultySample,
  DifficultyViewMode,
  ErrorProjection,
} from "./types";

/** Large fixed canvas so data-space clusters map to more pixels (scroll if needed). */
const CANVAS_W = 2400;
const CANVAS_H = 1600;

function sampleDataGeneration(sample: DifficultySample): DataGeneration {
  return resolveDataGeneration(sample);
}

export default function DifficultyFullscreenPage() {
  const [difficulty, setDifficulty] = useState<DifficultyCatalog | null>(null);
  const [loadError, setLoadError] = useState(false);
  const [dataGeneration, setDataGeneration] = useState<DataGeneration>("source_count");
  const [modelFilter, setModelFilter] = useState<string | null>(null);
  const [tierFilter, setTierFilter] = useState<TierFilterId>("all");
  const [viewMode, setViewMode] = useState<DifficultyViewMode>("error");
  const [errorProjection, setErrorProjection] = useState<ErrorProjection>("pca");
  const [metricsX, setMetricsX] = useState("voice_sdr");
  const [metricsY, setMetricsY] = useState("band_sdr_gap");
  const [selected, setSelected] = useState<DifficultySample | null>(null);
  const [blurMode, setBlurMode] = useState<string | null>(null);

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
        setDataGeneration(defaultDataGeneration((data.samples ?? []).map(sampleDataGeneration)));
      })
      .catch(() => setLoadError(true));

    fetch("/catalog.json")
      .then(async (response) => {
        if (!response.ok) return null;
        return (await response.json()) as { blur_mode?: string | null; models?: CatalogModel[] };
      })
      .then((data) => {
        if (data?.blur_mode) setBlurMode(data.blur_mode);
      })
      .catch(() => {
        /* optional for fullscreen labels */
      });
  }, []);

  const modelIds = useMemo(() => {
    if (!difficulty) return [];
    return [...new Set(difficulty.samples.map((s) => s.model))].sort();
  }, [difficulty]);

  const models: CatalogModel[] = useMemo(
    () =>
      modelIds.map((id) => ({
        id,
        label: friendlyModelLabel(id) ?? id,
        train_set: "",
      })),
    [modelIds],
  );

  const availableDataGenerations = useMemo(() => {
    if (!difficulty) return DATA_GENERATION_FILTERS.map((opt) => opt.id);
    const present = new Set(difficulty.samples.map(sampleDataGeneration));
    const ordered = DATA_GENERATION_FILTERS.map((opt) => opt.id).filter((id) => present.has(id));
    return ordered.length ? ordered : DATA_GENERATION_FILTERS.map((opt) => opt.id);
  }, [difficulty]);

  useEffect(() => {
    setTierFilter("all");
  }, [dataGeneration]);

  const axisKeys = useMemo(
    () => numericAxisKeys(difficulty?.axes ?? {}),
    [difficulty],
  );
  const metricsKeys = useMemo(
    () => metricAxisKeys(difficulty?.axes ?? {}),
    [difficulty],
  );
  const fixedDomains = useMemo(
    () => metricDomains(difficulty?.samples ?? [], metricsKeys),
    [difficulty, metricsKeys],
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
    samples = samples.filter((s) => sampleDataGeneration(s) === dataGeneration);
    if (modelFilter) samples = samples.filter((s) => s.model === modelFilter);
    if (tierFilter !== "all") samples = samples.filter((s) => s.tier === tierFilter);
    return samples;
  }, [difficulty, dataGeneration, modelFilter, tierFilter]);

  const filteredClusters = useMemo(() => {
    let clusters = difficulty?.clusters ?? [];
    const allowedTiers = new Set(filtered.map((s) => s.tier));
    if (modelFilter) clusters = clusters.filter((c) => c.model === modelFilter);
    clusters = clusters.filter((c) => allowedTiers.has(c.id));
    if (tierFilter !== "all") clusters = clusters.filter((c) => c.id === tierFilter);
    return clusters;
  }, [difficulty, filtered, modelFilter, tierFilter]);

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

  const statusExtra = [
    dataGeneration === "snr" ? "SNR" : "source count",
    `${CANVAS_W}×${CANVAS_H}`,
    viewMode === "error" && errorReady ? activeProjection : "",
  ].filter(Boolean);

  const dataGenerationIdsForBar =
    availableDataGenerations.length > 1 ? availableDataGenerations : undefined;

  return (
    <div className="difficulty-fs">
      <header className="difficulty-fs-bar">
        <a className="difficulty-fs-back" href="/">
          ← Listener
        </a>
        <div className="difficulty-fs-filters">
          <CatalogFilterBar
            models={models}
            modelFilter={modelFilter}
            onModelFilter={setModelFilter}
            tierFilter={tierFilter}
            onTierFilter={setTierFilter}
            dataGeneration={dataGeneration}
            onDataGeneration={setDataGeneration}
            availableDataGenerations={dataGenerationIdsForBar}
            statusCount={filtered.length}
            statusNounSingular="point"
            statusNounPlural="points"
            blurMode={blurMode}
            statusExtra={statusExtra}
          />
          <DifficultyViewControls
            errorReady={errorReady}
            umap8Ready={umap8Ready}
            umap15Ready={umap15Ready}
            viewMode={viewMode}
            onViewMode={setViewMode}
            activeProjection={activeProjection}
            onErrorProjection={setErrorProjection}
            metricsX={metricsX}
            metricsY={metricsY}
            onMetricsX={setMetricsX}
            onMetricsY={setMetricsY}
            metricsKeys={metricsKeys}
            axisKeys={axisKeys}
            axes={difficulty.axes}
            compactAxes
          />
        </div>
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
          fixedDomains={fixedDomains}
        />
      </div>
    </div>
  );
}
