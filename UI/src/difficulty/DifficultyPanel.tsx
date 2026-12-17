import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import MixCard from "../components/MixCard";
import CatalogFilterBar from "../components/filters/CatalogFilterBar";
import { resolveDataGeneration, type TierFilterId } from "../filters/catalogFilters";
import type { CatalogItem, CatalogModel, DataGeneration } from "../types";
import {
  axisLabel,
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
  AxisSpec,
  DifficultyCatalog,
  DifficultySample,
  DifficultyViewMode,
  ErrorProjection,
} from "./types";

const EXPORT_COMMAND = `python scripts/evaluation/export_difficulty_catalog.py`;

const LASSO_MEAN_KEYS = ["voice_sdr", "voice_sir", "voice_sar"];
const SPLIT_DEFAULT = 48;
const SPLIT_MIN = 32;
const SPLIT_MAX = 70;

type Props = {
  catalogItems: CatalogItem[];
  models: CatalogModel[];
  modelFilter: string | null;
  onModelFilter: (id: string) => void;
  blurMode?: string | null;
  dataGeneration: DataGeneration;
  onDataGeneration: (dataGeneration: DataGeneration) => void;
  availableDataGenerations: DataGeneration[];
  tierFilter?: TierFilterId;
  onTierFilter?: (id: TierFilterId) => void;
  /** When true, catalog filters live in the shell filter row. */
  hideCatalogFilters?: boolean;
};

function sampleDataGeneration(sample: DifficultySample): DataGeneration {
  return resolveDataGeneration(sample);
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
  blurMode = null,
  dataGeneration,
  onDataGeneration,
  availableDataGenerations,
  tierFilter: tierFilterProp,
  onTierFilter,
  hideCatalogFilters = false,
}: Props) {
  const [difficulty, setDifficulty] = useState<DifficultyCatalog | null>(null);
  const [loadError, setLoadError] = useState(false);
  const [tierFilterLocal, setTierFilterLocal] = useState<TierFilterId>("all");
  const [viewMode, setViewMode] = useState<DifficultyViewMode>("error");
  const [errorProjection, setErrorProjection] = useState<ErrorProjection>("pca");
  const [metricsX, setMetricsX] = useState("voice_sdr");
  const [metricsY, setMetricsY] = useState("band_sdr_gap");
  const [selectedSamples, setSelectedSamples] = useState<DifficultySample[]>([]);
  const [focused, setFocused] = useState<DifficultySample | null>(null);
  const [splitPct, setSplitPct] = useState(SPLIT_DEFAULT);

  const splitContainerRef = useRef<HTMLDivElement>(null);
  const draggingSplitRef = useRef(false);

  const tierFilter = tierFilterProp ?? tierFilterLocal;
  const setTierFilter = onTierFilter ?? setTierFilterLocal;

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
  }, [modelFilter, tierFilter, viewMode, errorProjection, dataGeneration]);

  useEffect(() => {
    if (!onTierFilter) setTierFilterLocal("all");
  }, [dataGeneration, onTierFilter]);

  useEffect(() => {
    const onMove = (event: MouseEvent) => {
      if (!draggingSplitRef.current || !splitContainerRef.current) return;
      const rect = splitContainerRef.current.getBoundingClientRect();
      if (rect.height <= 0) return;
      const pct = ((event.clientY - rect.top) / rect.height) * 100;
      setSplitPct(Math.min(SPLIT_MAX, Math.max(SPLIT_MIN, pct)));
    };
    const onUp = () => {
      draggingSplitRef.current = false;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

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
  /** Error map: tier is categorical (SDR color was a weak / messy signal on residual projections). */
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

  const gallerySamples = useMemo(() => {
    if (selectedSamples.length) return selectedSamples;
    if (focused) return [focused];
    return [];
  }, [selectedSamples, focused]);

  const onSelectionChange = useCallback((samples: DifficultySample[]) => {
    setSelectedSamples(samples);
  }, []);

  const onFocus = useCallback((sample: DifficultySample | null) => {
    setFocused(sample);
  }, []);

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

  const statusExtra = [
    dataGeneration === "snr" ? "SNR" : "source count",
    selectedSamples.length > 0 ? `${selectedSamples.length} selected` : "",
    viewMode === "error" && errorReady
      ? `error map (${activeProjection})`
      : "metrics",
    difficulty?.cutoff_hz ? `cutoff ${difficulty.cutoff_hz} Hz` : "",
  ].filter(Boolean);

  const dataGenerationIdsForBar =
    availableDataGenerations.length > 1 ? availableDataGenerations : undefined;

  return (
    <div className="difficulty-panel">
      <div className="difficulty-toolbar">
        {!hideCatalogFilters ? (
          <CatalogFilterBar
            models={models}
            modelFilter={modelFilter}
            onModelFilter={onModelFilter}
            tierFilter={tierFilter}
            onTierFilter={setTierFilter}
            dataGeneration={dataGeneration}
            onDataGeneration={onDataGeneration}
            availableDataGenerations={dataGenerationIdsForBar}
            statusCount={filtered.length}
            statusNounSingular="point"
            statusNounPlural="points"
            blurMode={blurMode}
            statusExtra={statusExtra}
          />
        ) : (
          <p className="count difficulty-status">
            {filtered.length} point{filtered.length === 1 ? "" : "s"}
            {statusExtra.length ? ` · ${statusExtra.join(" · ")}` : ""}
          </p>
        )}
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
          axes={difficulty!.axes}
          compactAxes={hideCatalogFilters}
          showFullscreenLink
        />
      </div>

      <div className="difficulty-split" ref={splitContainerRef}>
        <div className="difficulty-split-top" style={{ height: `${splitPct}%` }}>
          <div className="difficulty-map-col">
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
              showColorLegend
              fixedDomains={fixedDomains}
            />
          </div>

          <aside className="difficulty-side-card" aria-label="Selection profile">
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

            <div className="difficulty-side-profile">
              {focused && focusedItem ? (
                <MixCard item={focusedItem} />
              ) : focused && !focusedItem ? (
                <section className="empty">
                  <h2>{focused.id}</h2>
                  <p className="muted">
                    Metrics loaded, but this clip is missing from catalog.json — re-export UI
                    samples.
                  </p>
                </section>
              ) : (
                <p className="muted difficulty-side-hint">
                  Click a point or brush a region to inspect stems.
                </p>
              )}
            </div>
          </aside>
        </div>

        <div
          className="difficulty-split-handle"
          role="separator"
          aria-orientation="horizontal"
          aria-valuemin={SPLIT_MIN}
          aria-valuemax={SPLIT_MAX}
          aria-valuenow={Math.round(splitPct)}
          aria-label="Resize scatter and gallery"
          title="Drag to resize scatter / gallery"
          onMouseDown={(event) => {
            event.preventDefault();
            draggingSplitRef.current = true;
          }}
        >
          <span className="difficulty-split-grip" />
        </div>

        <section className="difficulty-gallery" aria-label="Selected mixes">
          <div className="difficulty-gallery-bar">
            <span>
              {selectedSamples.length > 0
                ? `Selection · ${selectedSamples.length}`
                : focused
                  ? "Focused"
                  : "Gallery"}
            </span>
            {selectedSamples.length > 0 || focused ? (
              <button type="button" className="shell-seg" onClick={clearSelection}>
                Clear
              </button>
            ) : null}
          </div>
          <div className="difficulty-gallery-scroll">
            {gallerySamples.length > 0 ? (
              <div className="mix-grid difficulty-selection-grid">
                {gallerySamples.map((sample) => {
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
            ) : (
              <p className="muted difficulty-gallery-empty">
                Brush points on the map to fill this gallery. The scatter stays visible above.
              </p>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
