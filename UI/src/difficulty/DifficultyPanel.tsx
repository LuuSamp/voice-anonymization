import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import CatalogFilterBar from "../components/filters/CatalogFilterBar";
import { resolveDataGeneration, type TierFilterId } from "../filters/catalogFilters";
import type { CatalogItem, CatalogModel, DataGeneration } from "../types";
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
import SelectionStatsPanel from "./SelectionStatsPanel";
import SpectrogramGallery from "./SpectrogramGallery";
import type {
  AxisSpec,
  DifficultyCatalog,
  DifficultySample,
  DifficultyViewMode,
  ErrorProjection,
} from "./types";

const EXPORT_COMMAND = `python scripts/evaluation/export_difficulty_catalog.py`;

const SPLIT_DEFAULT = 58;
const SPLIT_MIN = 32;
const SPLIT_MAX = 70;

const TIER_LABEL: Record<string, string> = {
  sparse: "Sparse",
  moderate: "Moderate",
  dense: "Dense",
  low: "Low",
  medium: "Medium",
  high: "High",
};

export type DifficultyViewChrome = {
  errorReady: boolean;
  umap8Ready: boolean;
  umap15Ready: boolean;
  viewMode: DifficultyViewMode;
  onViewMode: (mode: DifficultyViewMode) => void;
  activeProjection: ErrorProjection;
  onErrorProjection: (projection: ErrorProjection) => void;
  metricsX: string;
  metricsY: string;
  onMetricsX: (key: string) => void;
  onMetricsY: (key: string) => void;
  metricsKeys: string[];
  axisKeys: string[];
  axes: Record<string, AxisSpec>;
};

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
  /** When true, catalog filters + view chrome live in the shell filter row. */
  hideCatalogFilters?: boolean;
  /** Shell status line (point count / extras). */
  onStatusChange?: (info: { count: number; extra: string[] }) => void;
  /** Shell trailing View/Proj controls. */
  onViewChromeChange?: (chrome: DifficultyViewChrome | null) => void;
};

function sampleDataGeneration(sample: DifficultySample): DataGeneration {
  return resolveDataGeneration(sample);
}

function sampleKey(sample: DifficultySample): string {
  return `${sample.model}:${sample.id}`;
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

function tierLabel(tier: string): string {
  return TIER_LABEL[tier] ?? tier;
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
  onStatusChange,
  onViewChromeChange,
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
  const [refB, setRefB] = useState<DifficultySample | null>(null);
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
        const ready = hasErrorMap(data);
        setViewMode(ready ? "error" : "metrics");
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

  const clearSelection = useCallback(() => {
    setSelectedSamples([]);
    setFocused(null);
  }, []);

  useEffect(() => {
    clearSelection();
  }, [modelFilter, tierFilter, viewMode, errorProjection, dataGeneration, clearSelection]);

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

  const selectedIds = useMemo(
    () => new Set(selectedSamples.map(sampleKey)),
    [selectedSamples],
  );

  const restSamples = useMemo(() => {
    if (!selectedSamples.length) return [];
    return filtered.filter((sample) => !selectedIds.has(sampleKey(sample)));
  }, [filtered, selectedIds, selectedSamples.length]);

  const focusedId = focused ? sampleKey(focused) : null;

  const findItem = useCallback(
    (sample: DifficultySample) => findCatalogItem(catalogItems, sample, modelFilter),
    [catalogItems, modelFilter],
  );

  const statusExtra = useMemo(
    () =>
      [
        dataGeneration === "snr" ? "SNR" : "source count",
        selectedSamples.length > 0 ? `${selectedSamples.length} selected` : "",
        viewMode === "error" && errorReady
          ? `error map (${activeProjection})`
          : "metrics",
        difficulty?.cutoff_hz ? `cutoff ${difficulty.cutoff_hz} Hz` : "",
      ].filter(Boolean),
    [
      dataGeneration,
      selectedSamples.length,
      viewMode,
      errorReady,
      activeProjection,
      difficulty?.cutoff_hz,
    ],
  );

  useEffect(() => {
    onStatusChange?.({ count: filtered.length, extra: statusExtra });
  }, [filtered.length, statusExtra, onStatusChange]);

  useEffect(() => {
    if (!hideCatalogFilters || !difficulty) {
      onViewChromeChange?.(null);
      return;
    }
    onViewChromeChange?.({
      errorReady,
      umap8Ready,
      umap15Ready,
      viewMode,
      onViewMode: setViewMode,
      activeProjection,
      onErrorProjection: setErrorProjection,
      metricsX,
      metricsY,
      onMetricsX: setMetricsX,
      onMetricsY: setMetricsY,
      metricsKeys,
      axisKeys,
      axes: difficulty.axes,
    });
    return () => onViewChromeChange?.(null);
  }, [
    hideCatalogFilters,
    difficulty,
    errorReady,
    umap8Ready,
    umap15Ready,
    viewMode,
    activeProjection,
    metricsX,
    metricsY,
    metricsKeys,
    axisKeys,
    onViewChromeChange,
  ]);

  const onSelectionChange = useCallback((samples: DifficultySample[]) => {
    setSelectedSamples(samples);
  }, []);

  const onFocus = useCallback((sample: DifficultySample | null) => {
    setFocused((prev) => {
      if (sample && prev && sampleKey(prev) !== sampleKey(sample)) {
        setRefB(prev);
      }
      return sample;
    });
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

  const dataGenerationIdsForBar =
    availableDataGenerations.length > 1 ? availableDataGenerations : undefined;

  let toolbar: ReactNode = null;
  if (!hideCatalogFilters) {
    toolbar = (
      <div className="difficulty-toolbar">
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
          showFullscreenLink
        />
      </div>
    );
  }

  return (
    <div className="difficulty-panel">
      {toolbar}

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

          <SelectionStatsPanel
            axes={difficulty!.axes}
            filtered={filtered}
            selected={selectedSamples}
            rest={restSamples}
            findItem={findItem}
            refA={focused}
            refB={refB}
            tierLabel={tierLabel}
          />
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

        <SpectrogramGallery
          filtered={filtered}
          selected={selectedSamples}
          rest={restSamples}
          focused={focused}
          findItem={findItem}
          sampleKey={sampleKey}
          onFocus={(sample) => setFocused(sample)}
          onClear={clearSelection}
        />
      </div>
    </div>
  );
}
