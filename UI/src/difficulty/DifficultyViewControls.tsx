import { axisLabel, errorProjectionLabel } from "./axes";
import type { AxisSpec, DifficultyViewMode, ErrorProjection } from "./types";
import FilterGroup from "../components/filters/FilterGroup";

type Props = {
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
  /** Compact inline X/Y labels for fullscreen / shell bar. */
  compactAxes?: boolean;
  showFullscreenLink?: boolean;
  /** Single-row shell chrome (no FilterGroup titles). */
  variant?: "stack" | "inline";
};

export default function DifficultyViewControls({
  errorReady,
  umap8Ready,
  umap15Ready,
  viewMode,
  onViewMode,
  activeProjection,
  onErrorProjection,
  metricsX,
  metricsY,
  onMetricsX,
  onMetricsY,
  metricsKeys,
  axisKeys,
  axes,
  compactAxes = false,
  showFullscreenLink = false,
  variant = "stack",
}: Props) {
  const showProjection = viewMode === "error" && errorReady;
  const showAxes = viewMode === "metrics" || !errorReady;
  const axisOptions = metricsKeys.length ? metricsKeys : axisKeys;

  if (variant === "inline") {
    return (
      <>
        {errorReady ? (
          <div className="shell-filter-group">
            <span className="shell-filter-label">View</span>
            <div className="shell-segment" role="tablist" aria-label="Difficulty view">
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === "error"}
                className={viewMode === "error" ? "shell-seg active" : "shell-seg"}
                onClick={() => onViewMode("error")}
              >
                Error map
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={viewMode === "metrics"}
                className={viewMode === "metrics" ? "shell-seg active" : "shell-seg"}
                onClick={() => onViewMode("metrics")}
              >
                Metrics
              </button>
            </div>
          </div>
        ) : null}

        {showProjection ? (
          <div className="shell-filter-group">
            <span className="shell-filter-label">Proj</span>
            <div className="shell-segment" role="tablist" aria-label="Error projection">
              <button
                type="button"
                role="tab"
                aria-selected={activeProjection === "pca"}
                className={activeProjection === "pca" ? "shell-seg active" : "shell-seg"}
                onClick={() => onErrorProjection("pca")}
                title={`Axes locked to ${errorProjectionLabel("pca")}`}
              >
                PCA
              </button>
              {umap8Ready ? (
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeProjection === "umap8"}
                  className={activeProjection === "umap8" ? "shell-seg active" : "shell-seg"}
                  onClick={() => onErrorProjection("umap8")}
                  title={`Axes locked to ${errorProjectionLabel("umap8")}`}
                >
                  UMAP-8
                </button>
              ) : null}
              {umap15Ready ? (
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeProjection === "umap15"}
                  className={activeProjection === "umap15" ? "shell-seg active" : "shell-seg"}
                  onClick={() => onErrorProjection("umap15")}
                  title={`Axes locked to ${errorProjectionLabel("umap15")}`}
                >
                  UMAP-15
                </button>
              ) : null}
            </div>
          </div>
        ) : null}

        {showAxes ? (
          <div className="shell-filter-group shell-filter-axes">
            <span className="shell-filter-label">Axes</span>
            <label className="shell-axis-field">
              <span className="shell-axis-key">X</span>
              <select value={metricsX} onChange={(e) => onMetricsX(e.target.value)}>
                {axisOptions.map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(axes, key)}
                  </option>
                ))}
              </select>
            </label>
            <label className="shell-axis-field">
              <span className="shell-axis-key">Y</span>
              <select value={metricsY} onChange={(e) => onMetricsY(e.target.value)}>
                {axisOptions.map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(axes, key)}
                  </option>
                ))}
              </select>
            </label>
          </div>
        ) : null}

        {showFullscreenLink ? (
          <a className="shell-fullscreen-link" href="/difficulty">
            Fullscreen
          </a>
        ) : null}
      </>
    );
  }

  return (
    <div className="difficulty-view-controls">
      {errorReady ? (
        <FilterGroup title="Map view">
          <div className="filters" role="tablist" aria-label="Difficulty view">
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "error"}
              className={viewMode === "error" ? "filter active" : "filter"}
              onClick={() => onViewMode("error")}
            >
              Error map
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "metrics"}
              className={viewMode === "metrics" ? "filter active" : "filter"}
              onClick={() => onViewMode("metrics")}
            >
              Metrics
            </button>
          </div>
        </FilterGroup>
      ) : null}

      {showProjection ? (
        <FilterGroup title="Projection">
          <div className="filters" role="tablist" aria-label="Error projection">
            <button
              type="button"
              role="tab"
              aria-selected={activeProjection === "pca"}
              className={activeProjection === "pca" ? "filter active" : "filter"}
              onClick={() => onErrorProjection("pca")}
            >
              PCA
            </button>
            {umap8Ready ? (
              <button
                type="button"
                role="tab"
                aria-selected={activeProjection === "umap8"}
                className={activeProjection === "umap8" ? "filter active" : "filter"}
                onClick={() => onErrorProjection("umap8")}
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
                onClick={() => onErrorProjection("umap15")}
              >
                UMAP-15
              </button>
            ) : null}
          </div>
          <p className="axis-locked muted">
            Axes locked to {errorProjectionLabel(activeProjection)} · color = tier
          </p>
        </FilterGroup>
      ) : null}

      {showAxes ? (
        <FilterGroup title="Axes">
          <div className="axis-selects">
            <label className="axis-field">
              {compactAxes ? "X" : "X axis"}
              <select value={metricsX} onChange={(e) => onMetricsX(e.target.value)}>
                {axisOptions.map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(axes, key)}
                  </option>
                ))}
              </select>
            </label>
            <label className="axis-field">
              {compactAxes ? "Y" : "Y axis"}
              <select value={metricsY} onChange={(e) => onMetricsY(e.target.value)}>
                {axisOptions.map((key) => (
                  <option key={key} value={key}>
                    {axisLabel(axes, key)}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </FilterGroup>
      ) : null}

      {showFullscreenLink ? (
        <p className="difficulty-fullscreen-link">
          <a href="/difficulty">Open fullscreen map →</a>
        </p>
      ) : null}
    </div>
  );
}
