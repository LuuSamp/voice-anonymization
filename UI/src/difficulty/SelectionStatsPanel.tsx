import { useMemo, useState } from "react";
import SpecTile from "../components/SpecTile";
import type { CatalogItem, StemKey } from "../types";
import type { PlayerStemOption } from "../hooks/useSharedPlayer";
import type { AxisSpec, DifficultySample } from "./types";
import {
  SDR_HIST_MAX,
  SDR_HIST_MIN,
  sdrHistograms,
  summaryRows,
  tierMixes,
  topTagStats,
} from "./selectionStats";

const STEM_ORDER: { key: StemKey; label: string }[] = [
  { key: "mix", label: "Mix" },
  { key: "voice_est", label: "Voice" },
  { key: "background_est", label: "Bg" },
  { key: "anonymized", label: "Anon" },
];

type Props = {
  axes: Record<string, AxisSpec>;
  filtered: DifficultySample[];
  selected: DifficultySample[];
  rest: DifficultySample[];
  findItem: (sample: DifficultySample) => CatalogItem | null;
  refA: DifficultySample | null;
  refB: DifficultySample | null;
  tierLabel: (tier: string) => string;
};

function stemOptions(item: CatalogItem): PlayerStemOption[] {
  return STEM_ORDER.flatMap(({ key, label }) => {
    const stem = item.stems?.[key];
    if (!stem?.wav) return [];
    return [{ key, label, id: `${item.id}:${key}`, src: stem.wav }];
  });
}

function sdrClass(sdr: number | null | undefined): string {
  if (typeof sdr !== "number") return "";
  if (sdr < -5) return "stat-sdr-bad";
  if (sdr < 3) return "stat-sdr-mid";
  return "stat-sdr-good";
}

export default function SelectionStatsPanel({
  axes,
  filtered,
  selected,
  rest,
  findItem,
  refA,
  refB,
  tierLabel,
}: Props) {
  const [tab, setTab] = useState<"profile" | "ab">("profile");
  const hasBrush = selected.length > 0;

  const rows = useMemo(
    () => summaryRows(filtered, selected, rest, axes, hasBrush),
    [filtered, selected, rest, axes, hasBrush],
  );

  const hist = useMemo(
    () => sdrHistograms(filtered, hasBrush ? selected : filtered),
    [filtered, selected, hasBrush],
  );

  const tiers = useMemo(
    () => tierMixes(selected, rest, filtered, hasBrush),
    [selected, rest, filtered, hasBrush],
  );

  const tags = useMemo(
    () => topTagStats(filtered, selected, rest, findItem, hasBrush),
    [filtered, selected, rest, findItem, hasBrush],
  );

  const refAItem = refA ? findItem(refA) : null;
  const refBItem = refB ? findItem(refB) : null;
  const deltaSdr =
    refA && refB &&
    typeof refA.features.voice_sdr === "number" &&
    typeof refB.features.voice_sdr === "number"
      ? refB.features.voice_sdr - refA.features.voice_sdr
      : null;

  return (
    <aside className="difficulty-side-card selection-stats" aria-label="Selection profile">
      <div className="selection-stats-table-wrap">
        <div className="selection-stats-heading">
          <span className="selection-stats-title">
            {hasBrush
              ? `Selection (n=${selected.length}) vs Rest (n=${rest.length})`
              : `Global summary (n=${filtered.length})`}
          </span>
          {!hasBrush ? (
            <span className="selection-stats-hint">Drag plot to brush</span>
          ) : null}
        </div>
        <table className="selection-stats-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Global</th>
              <th>Sel</th>
              <th>Rest</th>
              <th>Δ</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key}>
                <td className="selection-stats-metric">{r.label}</td>
                <td>{r.global !== null ? r.global.toFixed(1) : "—"}</td>
                <td className="selection-stats-sel">
                  {r.sel !== null ? r.sel.toFixed(1) : "—"}
                </td>
                <td>{r.rest !== null ? r.rest.toFixed(1) : "—"}</td>
                <td
                  className={
                    r.delta === null
                      ? "selection-stats-delta muted"
                      : r.delta >= 0
                        ? "selection-stats-delta positive"
                        : "selection-stats-delta negative"
                  }
                >
                  {r.delta !== null
                    ? `${r.delta >= 0 ? "+" : ""}${r.delta.toFixed(1)}`
                    : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="selection-stats-profile">
        <div className="selection-stats-tabs">
          <div className="shell-segment" role="tablist" aria-label="Profile mode">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "profile"}
              className={tab === "profile" ? "shell-seg active" : "shell-seg"}
              onClick={() => setTab("profile")}
            >
              Profile
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "ab"}
              className={tab === "ab" ? "shell-seg active" : "shell-seg"}
              onClick={() => setTab("ab")}
            >
              A vs B
            </button>
          </div>
          {tab === "ab" && deltaSdr !== null ? (
            <span className="selection-stats-ab-delta">
              Δ SDR: {deltaSdr >= 0 ? "+" : ""}
              {deltaSdr.toFixed(1)} dB
            </span>
          ) : null}
        </div>

        {tab === "profile" ? (
          <div className="selection-stats-profile-body">
            <div>
              <div className="selection-stats-subhead">
                <span>SDR distribution (global gray · sel blue)</span>
                <span className="mono">
                  {SDR_HIST_MIN} → +{SDR_HIST_MAX} dB
                </span>
              </div>
              <div className="selection-stats-hist" aria-hidden>
                {hist.gHist.map((g, i) => (
                  <div key={i} className="selection-stats-hist-bin">
                    <div
                      className="selection-stats-hist-g"
                      style={{ height: `${(g / hist.maxBin) * 100}%` }}
                    />
                    <div
                      className="selection-stats-hist-s"
                      style={{ height: `${(hist.sHist[i] / hist.maxBin) * 100}%` }}
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="selection-stats-tiers">
              <div className="selection-stats-tier-row">
                <span>Sel</span>
                <div className="selection-stats-tier-bar">
                  <div style={{ width: `${tiers.sel.low}%`, background: "var(--tier-stop-1)" }} />
                  <div style={{ width: `${tiers.sel.medium}%`, background: "var(--tier-stop-2)" }} />
                  <div style={{ width: `${tiers.sel.high}%`, background: "var(--tier-stop-3)" }} />
                </div>
              </div>
              {hasBrush ? (
                <div className="selection-stats-tier-row">
                  <span>Rest</span>
                  <div className="selection-stats-tier-bar dim">
                    <div style={{ width: `${tiers.rest.low}%`, background: "var(--tier-stop-1)" }} />
                    <div
                      style={{ width: `${tiers.rest.medium}%`, background: "var(--tier-stop-2)" }}
                    />
                    <div style={{ width: `${tiers.rest.high}%`, background: "var(--tier-stop-3)" }} />
                  </div>
                </div>
              ) : null}
            </div>

            <div className="selection-stats-tags">
              <div className="selection-stats-subhead">
                Top tags {hasBrush ? "(enriched in sel vs rest)" : "(overall)"}
              </div>
              {tags.length ? (
                tags.map((ts) => (
                  <div key={ts.tag} className="selection-stats-tag-row">
                    <span className="selection-stats-tag-name" title={ts.tag}>
                      {ts.tag}
                    </span>
                    <span className="mono">
                      <span className="selection-stats-sel">{ts.selPct.toFixed(0)}%</span>
                      {hasBrush ? <span className="muted"> vs {ts.restPct.toFixed(0)}%</span> : null}
                    </span>
                  </div>
                ))
              ) : (
                <p className="muted selection-stats-hint">No SONYC tags on matched catalog items</p>
              )}
            </div>
          </div>
        ) : (
          <div className="selection-stats-ab-body">
            {(
              [
                { tag: "A", sample: refA, item: refAItem, color: "ref-a" },
                { tag: "B", sample: refB, item: refBItem, color: "ref-b" },
              ] as const
            ).map(({ tag, sample, item, color }) =>
              sample && item ? (
                <div key={tag} className="selection-stats-ab-card">
                  <div className="selection-stats-ab-head">
                    <span>
                      <span className={color}>[{tag}]</span> {sample.id}
                    </span>
                    <span className={sdrClass(sample.features.voice_sdr)}>
                      SDR{" "}
                      {typeof sample.features.voice_sdr === "number"
                        ? sample.features.voice_sdr.toFixed(1)
                        : "—"}{" "}
                      dB
                    </span>
                  </div>
                  <div className="selection-stats-ab-specs">
                    {STEM_ORDER.map(({ key, label }) => {
                      const stem = item.stems?.[key];
                      if (!stem?.wav) return null;
                      return (
                        <SpecTile
                          key={key}
                          playId={`${item.id}:${key}`}
                          label={label}
                          wavUrl={stem.wav}
                          specUrl={stem.spec}
                          trackMeta={{
                            title: item.id,
                            stemKey: key,
                            stemLabel: label,
                            badge: tierLabel(sample.tier),
                            stems: stemOptions(item),
                          }}
                        />
                      );
                    })}
                  </div>
                </div>
              ) : (
                <p key={tag} className="muted selection-stats-hint">
                  Pin [{tag}] from the gallery to compare.
                </p>
              ),
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
