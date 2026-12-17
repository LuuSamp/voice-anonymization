import { useCallback, useEffect, useMemo, useState } from "react";
import AppHeader, { type PageId } from "./components/AppHeader";
import MixCard from "./components/MixCard";
import VoiceCard from "./components/VoiceCard";
import ImportPanel from "./components/ImportPanel";
import CatalogFilterBar from "./components/filters/CatalogFilterBar";
import StickyPlayerDock from "./components/StickyPlayerDock";
import DifficultyPanel, { type DifficultyViewChrome } from "./difficulty/DifficultyPanel";
import DifficultyViewControls from "./difficulty/DifficultyViewControls";
import {
  DATA_GENERATION_FILTERS,
  defaultDataGeneration,
  resolveDataGeneration,
  type TierFilterId,
} from "./filters/catalogFilters";
import { SharedPlayerProvider } from "./hooks/useSharedPlayer";
import type { Catalog, CatalogItem, CatalogModel, DataGeneration } from "./types";

const GENERATE_COMMAND = `python scripts/pipeline/generate_ui_samples.py`;

const TIER_RANK: Record<string, number> = {
  sparse: 0,
  moderate: 1,
  dense: 2,
  low: 3,
  medium: 4,
  high: 5,
};

function itemDataGeneration(item: CatalogItem): DataGeneration {
  return resolveDataGeneration(item);
}

function sortItems(items: CatalogItem[]): CatalogItem[] {
  return [...items].sort((a, b) => {
    const modelDelta = (a.model ?? "").localeCompare(b.model ?? "");
    if (modelDelta !== 0) return modelDelta;
    const genDelta = itemDataGeneration(a).localeCompare(itemDataGeneration(b));
    if (genDelta !== 0) return genDelta;
    const tierDelta = (TIER_RANK[a.tier] ?? 99) - (TIER_RANK[b.tier] ?? 99);
    if (tierDelta !== 0) return tierDelta;
    if (a.n_interferers !== b.n_interferers) return a.n_interferers - b.n_interferers;
    return a.id.localeCompare(b.id);
  });
}

function catalogModels(catalog: Catalog | null): CatalogModel[] {
  if (!catalog) return [];
  if (catalog.models?.length) return catalog.models;
  const ids = [...new Set((catalog.items ?? []).map((item) => item.model).filter(Boolean))] as string[];
  return ids.map((id) => ({ id, label: id, train_set: "" }));
}

function EmptyState({ title, body }: { title: string; body: string }) {
  return (
    <section className="empty">
      <h2>{title}</h2>
      <p>{body}</p>
      <pre>
        <code>{GENERATE_COMMAND}</code>
      </pre>
      <p className="muted">Then refresh this page.</p>
    </section>
  );
}

export default function App() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [loadError, setLoadError] = useState(false);
  const [page, setPage] = useState<PageId>("difficulty");
  const [dataGeneration, setDataGeneration] = useState<DataGeneration>("source_count");
  const [filter, setFilter] = useState<TierFilterId>("all");
  const [modelFilter, setModelFilter] = useState<string | null>(null);
  const [difficultyStatus, setDifficultyStatus] = useState<{
    count: number;
    extra: string[];
  } | null>(null);
  const [viewChrome, setViewChrome] = useState<DifficultyViewChrome | null>(null);

  useEffect(() => {
    fetch("/catalog.json")
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return (await response.json()) as Catalog;
      })
      .then((data) => {
        const items = sortItems(data.items ?? []);
        setCatalog({
          ...data,
          items,
          voices: [...(data.voices ?? [])].sort((a, b) => a.id.localeCompare(b.id)),
        });
        setDataGeneration(defaultDataGeneration(items.map(itemDataGeneration)));
      })
      .catch(() => setLoadError(true));
  }, []);

  const models = useMemo(() => catalogModels(catalog), [catalog]);

  const availableDataGenerations = useMemo(() => {
    const present = new Set((catalog?.items ?? []).map(itemDataGeneration));
    const ordered = DATA_GENERATION_FILTERS.map((opt) => opt.id).filter((id) => present.has(id));
    return ordered.length ? ordered : DATA_GENERATION_FILTERS.map((opt) => opt.id);
  }, [catalog]);

  useEffect(() => {
    if (!models.length) {
      setModelFilter(null);
      return;
    }
    setModelFilter((current) => {
      if (current && models.some((m) => m.id === current)) return current;
      return models[0].id;
    });
  }, [models]);

  useEffect(() => {
    setFilter("all");
  }, [dataGeneration]);

  useEffect(() => {
    if (page !== "difficulty") {
      setViewChrome(null);
      setDifficultyStatus(null);
    }
  }, [page]);

  const visibleMixes = useMemo(() => {
    let items = catalog?.items ?? [];
    items = items.filter((item) => itemDataGeneration(item) === dataGeneration);
    if (modelFilter) items = items.filter((item) => (item.model ?? models[0]?.id) === modelFilter);
    if (filter !== "all") items = items.filter((item) => item.tier === filter);
    return items;
  }, [catalog, dataGeneration, filter, modelFilter, models]);

  const voices = catalog?.voices ?? [];
  const loading = catalog === null && !loadError;
  const mixesEmpty = loadError || (catalog !== null && catalog.items.length === 0);
  const voicesEmpty = loadError || (catalog !== null && voices.length === 0);
  const dataGenerationIdsForBar =
    availableDataGenerations.length > 1 ? availableDataGenerations : undefined;
  const showCatalogFilters = page === "mixes" || page === "difficulty";

  const onStatusChange = useCallback((info: { count: number; extra: string[] }) => {
    setDifficultyStatus(info);
  }, []);

  const onViewChromeChange = useCallback((chrome: DifficultyViewChrome | null) => {
    setViewChrome(chrome);
  }, []);

  const filterStatusCount =
    page === "difficulty" ? (difficultyStatus?.count ?? 0) : visibleMixes.length;
  const filterStatusNounSingular = page === "difficulty" ? "point" : "mix";
  const filterStatusNounPlural = page === "difficulty" ? "points" : "mixes";
  const filterStatusExtra =
    page === "difficulty"
      ? (difficultyStatus?.extra ?? [])
      : [dataGeneration === "snr" ? "SNR" : "source count"];

  return (
    <SharedPlayerProvider enableShortcuts>
      <div className="app-shell">
        <AppHeader
          page={page}
          onPage={setPage}
          catalog={catalog}
          loading={loading}
        />

        {showCatalogFilters ? (
          <CatalogFilterBar
            compact
            models={models}
            modelFilter={modelFilter}
            onModelFilter={setModelFilter}
            tierFilter={filter}
            onTierFilter={setFilter}
            dataGeneration={dataGeneration}
            onDataGeneration={setDataGeneration}
            availableDataGenerations={dataGenerationIdsForBar}
            statusCount={filterStatusCount}
            statusNounSingular={filterStatusNounSingular}
            statusNounPlural={filterStatusNounPlural}
            blurMode={catalog?.blur_mode ?? null}
            statusExtra={filterStatusExtra}
            trailing={
              page === "difficulty" && viewChrome ? (
                <DifficultyViewControls
                  variant="inline"
                  errorReady={viewChrome.errorReady}
                  umap8Ready={viewChrome.umap8Ready}
                  umap15Ready={viewChrome.umap15Ready}
                  viewMode={viewChrome.viewMode}
                  onViewMode={viewChrome.onViewMode}
                  activeProjection={viewChrome.activeProjection}
                  onErrorProjection={viewChrome.onErrorProjection}
                  metricsX={viewChrome.metricsX}
                  metricsY={viewChrome.metricsY}
                  onMetricsX={viewChrome.onMetricsX}
                  onMetricsY={viewChrome.onMetricsY}
                  metricsKeys={viewChrome.metricsKeys}
                  axisKeys={viewChrome.axisKeys}
                  axes={viewChrome.axes}
                  showFullscreenLink
                />
              ) : null
            }
          />
        ) : null}

        <main className="app-main">
          {page === "import" ? (
            <div className="pane pane-import">
              <ImportPanel />
            </div>
          ) : page === "difficulty" ? (
            <div className="pane pane-difficulty">
              <DifficultyPanel
                catalogItems={catalog?.items ?? []}
                models={models}
                modelFilter={modelFilter}
                onModelFilter={setModelFilter}
                blurMode={catalog?.blur_mode ?? null}
                dataGeneration={dataGeneration}
                onDataGeneration={setDataGeneration}
                availableDataGenerations={availableDataGenerations}
                tierFilter={filter}
                onTierFilter={setFilter}
                hideCatalogFilters
                onStatusChange={onStatusChange}
                onViewChromeChange={onViewChromeChange}
              />
            </div>
          ) : page === "mixes" ? (
            <div className="pane pane-mixes">
              {loading ? (
                <p className="count">Loading catalog…</p>
              ) : mixesEmpty ? (
                <EmptyState
                  title="No mix samples yet"
                  body="Generate mixes if needed, then run the exporter so this page can load spectrograms and stems."
                />
              ) : (
                <div className="mix-grid">
                  {visibleMixes.map((item) => (
                    <MixCard key={`${item.model ?? "default"}:${item.id}`} item={item} />
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="pane pane-voices">
              {loading ? (
                <p className="count">Loading catalog…</p>
              ) : voicesEmpty ? (
                <EmptyState
                  title="No voice samples yet"
                  body="Run the exporter with LibriSpeech available (default datasets/LibriSpeech/test-clean). Voices are blurred in isolation — no U-Net, no background."
                />
              ) : (
                <>
                  <p className="count pane-count">
                    {voices.length} voice{voices.length === 1 ? "" : "s"}
                  </p>
                  <div className="list">
                    {voices.map((item) => (
                      <VoiceCard key={item.id} item={item} />
                    ))}
                  </div>
                </>
              )}
            </div>
          )}
        </main>

        <StickyPlayerDock />
      </div>
    </SharedPlayerProvider>
  );
}
