import { useEffect, useRef, useState } from "react";
import { blurModeLabel } from "../filters/catalogFilters";
import type { Catalog } from "../types";

export type PageId = "mixes" | "difficulty" | "voices" | "import";

const PAGE_TABS: { id: PageId; label: string }[] = [
  { id: "mixes", label: "Mixes" },
  { id: "difficulty", label: "Difficulty" },
  { id: "voices", label: "Voices" },
  { id: "import", label: "Import" },
];

type Props = {
  page: PageId;
  onPage: (page: PageId) => void;
  catalog: Catalog | null;
  loading: boolean;
  statusExtra?: string[];
};

export default function AppHeader({
  page,
  onPage,
  catalog,
  loading,
  statusExtra = [],
}: Props) {
  const [metaOpen, setMetaOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const rootRef = useRef<HTMLElement>(null);

  useEffect(() => {
    if (!metaOpen && !helpOpen) return;
    const onPointer = (event: MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) {
        setMetaOpen(false);
        setHelpOpen(false);
      }
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMetaOpen(false);
        setHelpOpen(false);
      }
    };
    window.addEventListener("mousedown", onPointer);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onPointer);
      window.removeEventListener("keydown", onKey);
    };
  }, [metaOpen, helpOpen]);

  const mixCount = catalog?.items.length ?? 0;
  const voiceCount = catalog?.voices?.length ?? 0;
  const blur = blurModeLabel(catalog?.blur_mode) ?? catalog?.blur_mode;
  const metaBits = [
    loading ? "Loading…" : `${mixCount} mixes`,
    !loading && voiceCount ? `${voiceCount} voices` : null,
    blur ? `blur: ${blur}` : null,
    ...statusExtra,
  ].filter(Boolean);

  return (
    <header className="app-header" ref={rootRef}>
      <div className="app-header-brand">
        <span className="app-header-eyebrow">Listening UI</span>
        <h1 className="app-header-title">Voice anonymization listener</h1>
      </div>

      <nav className="app-header-tabs" role="tablist" aria-label="Sample type">
        {PAGE_TABS.map((option) => (
          <button
            key={option.id}
            type="button"
            role="tab"
            aria-selected={page === option.id}
            className={page === option.id ? "app-tab active" : "app-tab"}
            onClick={() => onPage(option.id)}
          >
            {option.label}
          </button>
        ))}
      </nav>

      <div className="app-header-actions">
        <button
          type="button"
          className="app-meta-pill"
          aria-expanded={metaOpen}
          onClick={() => {
            setMetaOpen((v) => !v);
            setHelpOpen(false);
          }}
        >
          {metaBits.join(" · ") || "Catalog"}
        </button>
        <button
          type="button"
          className="app-help-btn"
          aria-label="Keyboard shortcuts"
          aria-expanded={helpOpen}
          onClick={() => {
            setHelpOpen((v) => !v);
            setMetaOpen(false);
          }}
        >
          ?
        </button>

        {metaOpen ? (
          <div className="app-popover app-popover-meta" role="dialog" aria-label="Catalog metadata">
            <div className="app-popover-head">
              <strong>Pipeline metadata</strong>
              <button type="button" className="app-popover-close" onClick={() => setMetaOpen(false)}>
                ×
              </button>
            </div>
            <dl className="app-meta-list">
              <div>
                <dt>Generated</dt>
                <dd>{catalog?.generated_at ?? "—"}</dd>
              </div>
              <div>
                <dt>Mixes</dt>
                <dd>{mixCount}</dd>
              </div>
              <div>
                <dt>Voices</dt>
                <dd>{voiceCount}</dd>
              </div>
              <div>
                <dt>Blur mode</dt>
                <dd>{blur ?? "—"}</dd>
              </div>
              <div>
                <dt>Models</dt>
                <dd>
                  {(catalog?.models ?? []).map((m) => m.label || m.id).join(", ") || "—"}
                </dd>
              </div>
            </dl>
          </div>
        ) : null}

        {helpOpen ? (
          <div className="app-popover app-popover-help" role="dialog" aria-label="Keyboard shortcuts">
            <div className="app-popover-head">
              <strong>Keyboard shortcuts</strong>
              <button type="button" className="app-popover-close" onClick={() => setHelpOpen(false)}>
                ×
              </button>
            </div>
            <ul className="app-help-list">
              <li>
                <span>Play / Pause</span>
                <kbd>Space</kbd>
              </li>
              <li>
                <span>Switch mix stems</span>
                <kbd>1 – 4</kbd>
              </li>
              <li>
                <span>Stop</span>
                <kbd>Esc</kbd>
              </li>
            </ul>
          </div>
        ) : null}
      </div>
    </header>
  );
}
