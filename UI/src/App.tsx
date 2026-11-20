import { useEffect, useMemo, useState } from "react";
import MixCard from "./components/MixCard";
import VoiceCard from "./components/VoiceCard";
import ImportPanel from "./components/ImportPanel";
import CatalogFilterBar from "./components/filters/CatalogFilterBar";
import DifficultyPanel from "./difficulty/DifficultyPanel";
import {
  DATA_GENERATION_FILTERS,
  defaultDataGeneration,
  resolveDataGeneration,
  type TierFilterId,
} from "./filters/catalogFilters";
import { SharedPlayerProvider } from "./hooks/useSharedPlayer";
import type { Catalog, CatalogItem, CatalogModel, DataGeneration } from "./types";

const PAGE_TABS = [
  { id: "mixes" as const, label: "Mixes" },
  { id: "difficulty" as const, label: "Difficulty" },
  { id: "voices" as const, label: "Voices" },
  { id: "import" as const, label: "Import" },
];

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
  const [page, setPage] = useState<"mixes" | "difficulty" | "voices" | "import">("mixes");
  const [dataGeneration, setDataGeneration] = useState<DataGeneration>("source_count");
  const [filter, setFilter] = useState<TierFilterId>("all");
  const [modelFilter, setModelFilter] = useState<string | null>(null);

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

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">Listening UI</p>
        <h1>Voice anonymization listener</h1>
        <p className="lede">
          {page === "mixes"
            ? "Scan mix spectrograms (mix / anonymized / voice / background). Click a spectrogram to play."
            : page === "difficulty"
              ? "Compare separation difficulty across mixes — scatter by feature axes, then drill into stems."
              : page === "voices"
                ? "Clean speech (no background) vs the same utterance after blur only."
                : "Upload your own clip and run separate, blur, or the full pipeline."}
        </p>
      </header>

      <div className="tabs" role="tablist" aria-label="Sample type">
        {PAGE_TABS.map((option) => (
          <button
            key={option.id}
            type="button"
            role="tab"
            aria-selected={page === option.id}
            className={page === option.id ? "tab active" : "tab"}
            onClick={() => setPage(option.id)}
          >
            {option.label}
          </button>
        ))}
      </div>

      {page === "import" ? (
        <ImportPanel />
      ) : page === "difficulty" ? (
        <DifficultyPanel
          catalogItems={catalog?.items ?? []}
          models={models}
          modelFilter={modelFilter}
          onModelFilter={setModelFilter}
          blurMode={catalog?.blur_mode ?? null}
          dataGeneration={dataGeneration}
          onDataGeneration={setDataGeneration}
          availableDataGenerations={availableDataGenerations}
        />
      ) : page === "mixes" ? (
        <>
          {loading ? (
            <p className="count">Loading catalog…</p>
          ) : (
            <CatalogFilterBar
              models={models}
              modelFilter={modelFilter}
              onModelFilter={setModelFilter}
              tierFilter={filter}
              onTierFilter={setFilter}
              dataGeneration={dataGeneration}
              onDataGeneration={setDataGeneration}
              availableDataGenerations={dataGenerationIdsForBar}
              statusCount={visibleMixes.length}
              blurMode={catalog?.blur_mode ?? null}
              statusExtra={[dataGeneration === "snr" ? "SNR" : "source count"]}
            />
          )}
          {loading ? null : mixesEmpty ? (
            <EmptyState
              title="No mix samples yet"
              body="Generate mixes if needed, then run the exporter so this page can load spectrograms and stems."
            />
          ) : (
            <SharedPlayerProvider>
              <div className="mix-grid">
                {visibleMixes.map((item) => (
                  <MixCard key={`${item.model ?? "default"}:${item.id}`} item={item} />
                ))}
              </div>
            </SharedPlayerProvider>
          )}
        </>
      ) : loading ? (
        <p className="count">Loading catalog…</p>
      ) : voicesEmpty ? (
        <EmptyState
          title="No voice samples yet"
          body="Run the exporter with LibriSpeech available (default datasets/LibriSpeech/test-clean). Voices are blurred in isolation — no U-Net, no background."
        />
      ) : (
        <>
          <p className="count">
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
  );
}
