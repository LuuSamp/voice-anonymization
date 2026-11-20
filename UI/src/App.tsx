import { useEffect, useMemo, useState } from "react";
import MixCard from "./components/MixCard";
import VoiceCard from "./components/VoiceCard";
import ImportPanel from "./components/ImportPanel";
import DifficultyPanel from "./difficulty/DifficultyPanel";
import {
  defaultExperiment,
  EXPERIMENT_FILTERS,
  inferExperimentFromTier,
  tierFiltersFor,
} from "./experimentFilters";
import { SharedPlayerProvider } from "./hooks/useSharedPlayer";
import type { Catalog, CatalogItem, CatalogModel, Experiment, MixTier } from "./types";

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

function itemExperiment(item: CatalogItem): Experiment {
  if (item.experiment === "source_count" || item.experiment === "snr") {
    return item.experiment;
  }
  return inferExperimentFromTier(item.tier);
}

function sortItems(items: CatalogItem[]): CatalogItem[] {
  return [...items].sort((a, b) => {
    const modelDelta = (a.model ?? "").localeCompare(b.model ?? "");
    if (modelDelta !== 0) return modelDelta;
    const expDelta = itemExperiment(a).localeCompare(itemExperiment(b));
    if (expDelta !== 0) return expDelta;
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
  const [experiment, setExperiment] = useState<Experiment>("source_count");
  const [filter, setFilter] = useState<"all" | MixTier>("all");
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
        setExperiment(defaultExperiment(items.map(itemExperiment)));
      })
      .catch(() => setLoadError(true));
  }, []);

  const models = useMemo(() => catalogModels(catalog), [catalog]);

  const availableExperiments = useMemo(() => {
    const present = new Set((catalog?.items ?? []).map(itemExperiment));
    const ordered = EXPERIMENT_FILTERS.filter((opt) => present.has(opt.id));
    return ordered.length ? ordered : EXPERIMENT_FILTERS;
  }, [catalog]);

  const tierFilters = useMemo(() => tierFiltersFor(experiment), [experiment]);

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
  }, [experiment]);

  const visibleMixes = useMemo(() => {
    let items = catalog?.items ?? [];
    items = items.filter((item) => itemExperiment(item) === experiment);
    if (modelFilter) items = items.filter((item) => (item.model ?? models[0]?.id) === modelFilter);
    if (filter !== "all") items = items.filter((item) => item.tier === filter);
    return items;
  }, [catalog, experiment, filter, modelFilter, models]);

  const voices = catalog?.voices ?? [];
  const loading = catalog === null && !loadError;
  const mixesEmpty = loadError || (catalog !== null && catalog.items.length === 0);
  const voicesEmpty = loadError || (catalog !== null && voices.length === 0);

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
        {catalog?.blur_mode ? (
          <p className="meta">
            Blur mode: <strong>{catalog.blur_mode}</strong>
            {catalog.generated_at ? ` · ${new Date(catalog.generated_at).toLocaleString()}` : null}
          </p>
        ) : null}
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
          experiment={experiment}
          onExperiment={setExperiment}
          availableExperiments={availableExperiments}
        />
      ) : page === "mixes" ? (
        <>
          {availableExperiments.length > 1 ? (
            <div className="filters" role="tablist" aria-label="Experiment">
              {availableExperiments.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  role="tab"
                  aria-selected={experiment === opt.id}
                  className={experiment === opt.id ? "filter active" : "filter"}
                  onClick={() => setExperiment(opt.id)}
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
                  onClick={() => setModelFilter(model.id)}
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
                aria-selected={filter === option.id}
                className={filter === option.id ? "filter active" : "filter"}
                onClick={() => setFilter(option.id)}
              >
                {option.label}
              </button>
            ))}
          </div>
          {loading ? (
            <p className="count">Loading catalog…</p>
          ) : mixesEmpty ? (
            <EmptyState
              title="No mix samples yet"
              body="Generate mixes if needed, then run the exporter so this page can load spectrograms and stems."
            />
          ) : (
            <>
              <p className="count">
                {visibleMixes.length} mix{visibleMixes.length === 1 ? "" : "es"}
                {` · ${experiment === "snr" ? "SNR" : "source count"}`}
                {modelFilter ? ` · ${modelFilter}` : ""}
                {filter !== "all" ? ` · ${filter}` : ""}
              </p>
              <SharedPlayerProvider>
                <div className="mix-grid">
                  {visibleMixes.map((item) => (
                    <MixCard key={`${item.model ?? "default"}:${item.id}`} item={item} />
                  ))}
                </div>
              </SharedPlayerProvider>
            </>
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
