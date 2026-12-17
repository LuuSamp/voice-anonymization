import type { ReactNode } from "react";
import type { CatalogModel, DataGeneration } from "../../types";
import {
  DATA_GENERATION_FILTERS,
  DATA_GENERATION_HELPER,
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
  /** When omitted or fewer than two options, data-generation row is hidden. */
  dataGeneration?: DataGeneration;
  onDataGeneration?: (id: DataGeneration) => void;
  availableDataGenerations?: DataGeneration[];
  statusCount: number;
  statusNounSingular?: string;
  statusNounPlural?: string;
  blurMode?: string | null;
  statusExtra?: string[];
  className?: string;
  /** Single-row shell chrome (Mixes + Difficulty). */
  compact?: boolean;
  /** Extra controls appended after tier (e.g. Difficulty view). */
  trailing?: ReactNode;
};

export default function CatalogFilterBar({
  models,
  modelFilter,
  onModelFilter,
  tierFilter,
  onTierFilter,
  dataGeneration,
  onDataGeneration,
  availableDataGenerations,
  statusCount,
  statusNounSingular,
  statusNounPlural,
  blurMode,
  statusExtra,
  className,
  compact = false,
  trailing,
}: Props) {
  const showDataGeneration =
    Boolean(onDataGeneration) &&
    Array.isArray(availableDataGenerations) &&
    availableDataGenerations.length > 1;

  const active: DataGeneration = dataGeneration ?? "source_count";
  const tierOptions = tierFiltersFor(active);
  const tierTitle = active === "snr" ? "SNR tier" : "Scene density";
  const tierAria = active === "snr" ? "SNR tier" : "Scene density";
  const status = formatCatalogStatus({
    count: statusCount,
    nounSingular: statusNounSingular,
    nounPlural: statusNounPlural,
    modelId: modelFilter,
    models,
    blurMode: blurMode ?? null,
    extra: statusExtra,
  });

  if (compact) {
    return (
      <div
        className={["shell-filter-bar", className].filter(Boolean).join(" ")}
        role="toolbar"
        aria-label="Catalog filters"
      >
        <div className="shell-filter-groups">
          {models.length > 0 ? (
            <div className="shell-filter-group">
              <span className="shell-filter-label">Model</span>
              <div className="shell-segment" role="tablist" aria-label="Separator model">
                {models.map((model) => (
                  <button
                    key={model.id}
                    type="button"
                    role="tab"
                    aria-selected={modelFilter === model.id}
                    className={modelFilter === model.id ? "shell-seg active" : "shell-seg"}
                    onClick={() => onModelFilter(model.id)}
                    title={model.train_set ? `train_set: ${model.train_set}` : model.id}
                  >
                    {modelPillLabel(model)}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          {showDataGeneration ? (
            <div className="shell-filter-group">
              <span className="shell-filter-label">Gen</span>
              <div className="shell-segment" role="tablist" aria-label="Data generation">
                {DATA_GENERATION_FILTERS.filter((opt) =>
                  availableDataGenerations!.includes(opt.id),
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    role="tab"
                    aria-selected={active === opt.id}
                    className={active === opt.id ? "shell-seg active" : "shell-seg"}
                    onClick={() => onDataGeneration!(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          <div className="shell-filter-group">
            <span className="shell-filter-label">Tier</span>
            <div className="shell-segment" role="tablist" aria-label={tierAria}>
              {tierOptions.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  role="tab"
                  aria-selected={tierFilter === option.id}
                  className={tierFilter === option.id ? "shell-seg active" : "shell-seg"}
                  onClick={() => onTierFilter(option.id)}
                >
                  {option.label.replace(/\s*\(.*\)$/, "")}
                </button>
              ))}
            </div>
          </div>

          {trailing}
        </div>

        <p className="shell-filter-status" title={status}>
          {status}
        </p>
      </div>
    );
  }

  return (
    <div className={["catalog-filter-bar", className].filter(Boolean).join(" ")}>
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

      {showDataGeneration ? (
        <FilterGroup title="Data generation" helper={DATA_GENERATION_HELPER}>
          <div className="filters" role="tablist" aria-label="Data generation">
            {DATA_GENERATION_FILTERS.filter((opt) =>
              availableDataGenerations!.includes(opt.id),
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                role="tab"
                aria-selected={active === opt.id}
                className={active === opt.id ? "filter active" : "filter"}
                onClick={() => onDataGeneration!(opt.id)}
              >
                {opt.label}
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

      <p className="count catalog-filter-status">{status}</p>
    </div>
  );
}
