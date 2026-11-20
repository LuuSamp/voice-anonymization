import type { CatalogModel } from "../../types";
import {
  EXPERIMENT_FILTERS,
  type Experiment,
  SEPARATOR_MODEL_HELPER,
  formatCatalogStatus,
  modelPillLabel,
  tierFiltersFor,
  type TierFilterId,
} from "../../filters/catalogFilters";
import FilterGroup from "./FilterGroup";

type Props = {
  models: CatalogModel[];
  modelFilter: string | null;
  onModelFilter: (id: string) => void;
  tierFilter: TierFilterId;
  onTierFilter: (id: TierFilterId) => void;
  /** When omitted or empty, experiment row is hidden (main today). */
  experiment?: Experiment;
  onExperiment?: (id: Experiment) => void;
  availableExperiments?: Experiment[];
  statusCount: number;
  statusNounSingular?: string;
  statusNounPlural?: string;
  blurMode?: string | null;
  statusExtra?: string[];
  className?: string;
};

export default function CatalogFilterBar({
  models,
  modelFilter,
  onModelFilter,
  tierFilter,
  onTierFilter,
  experiment,
  onExperiment,
  availableExperiments,
  statusCount,
  statusNounSingular,
  statusNounPlural,
  blurMode,
  statusExtra,
  className,
}: Props) {
  const showExperiment =
    Boolean(onExperiment) &&
    Array.isArray(availableExperiments) &&
    availableExperiments.length > 1;

  const activeExperiment: Experiment = experiment ?? "source_count";
  const tierOptions = tierFiltersFor(activeExperiment);
  const tierTitle = activeExperiment === "snr" ? "SNR tier" : "Scene density";
  const tierAria = activeExperiment === "snr" ? "SNR tier" : "Scene density";

  return (
    <div className={["catalog-filter-bar", className].filter(Boolean).join(" ")}>
      {showExperiment ? (
        <FilterGroup title="Experiment">
          <div className="filters" role="tablist" aria-label="Experiment">
            {EXPERIMENT_FILTERS.filter((opt) => availableExperiments!.includes(opt.id)).map(
              (opt) => (
                <button
                  key={opt.id}
                  type="button"
                  role="tab"
                  aria-selected={activeExperiment === opt.id}
                  className={activeExperiment === opt.id ? "filter active" : "filter"}
                  onClick={() => onExperiment!(opt.id)}
                >
                  {opt.label}
                </button>
              ),
            )}
          </div>
        </FilterGroup>
      ) : null}

      {models.length > 0 ? (
        <FilterGroup title="Separator model" helper={SEPARATOR_MODEL_HELPER}>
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
                {modelPillLabel(model)}
              </button>
            ))}
          </div>
        </FilterGroup>
      ) : null}

      <FilterGroup title={tierTitle}>
        <div className="filters" role="tablist" aria-label={tierAria}>
          {tierOptions.map((option) => (
            <button
              key={option.id}
              type="button"
              role="tab"
              aria-selected={tierFilter === option.id}
              className={tierFilter === option.id ? "filter active" : "filter"}
              onClick={() => onTierFilter(option.id)}
            >
              {option.label}
            </button>
          ))}
        </div>
      </FilterGroup>

      <p className="count catalog-filter-status">
        {formatCatalogStatus({
          count: statusCount,
          nounSingular: statusNounSingular,
          nounPlural: statusNounPlural,
          modelId: modelFilter,
          models,
          blurMode: blurMode ?? null,
          extra: statusExtra,
        })}
      </p>
    </div>
  );
}
