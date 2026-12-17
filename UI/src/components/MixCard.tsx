import type { CatalogItem, LabeledSource, StemKey, StemPaths } from "../types";
import { useSharedPlayer, type PlayerStemOption } from "../hooks/useSharedPlayer";
import SpecTile from "./SpecTile";

const STEM_ORDER: { key: StemKey; label: string }[] = [
  { key: "mix", label: "Mix" },
  { key: "voice_est", label: "Voice" },
  { key: "background_est", label: "Background" },
  { key: "anonymized", label: "Anonymized" },
];

const TIER_LABEL: Record<string, string> = {
  sparse: "Sparse",
  moderate: "Moderate",
  dense: "Dense",
  low: "Low",
  medium: "Medium",
  high: "High",
};

const SNR_TIERS = new Set(["low", "medium", "high"]);

function resolveStems(item: CatalogItem): Partial<Record<StemKey, StemPaths>> {
  if (item.stems && Object.keys(item.stems).length) {
    return item.stems;
  }
  return {
    mix: { wav: item.original, spec: "" },
    anonymized: { wav: item.anonymized, spec: "" },
  };
}

export default function MixCard({ item }: { item: CatalogItem }) {
  const { playingId } = useSharedPlayer();
  const stems = resolveStems(item);
  const generation = item.data_generation;
  const isSnr =
    generation === "snr" ||
    (!generation && SNR_TIERS.has(item.tier)) ||
    (!generation && SNR_TIERS.has(item.snr_tier));
  const tierKey = isSnr ? item.snr_tier || item.tier : item.tier;
  const tierName = TIER_LABEL[tierKey] ?? tierKey;
  const badgeText = isSnr
    ? tierName
    : `${tierName} · ${item.n_interferers} ${item.n_interferers === 1 ? "interferer" : "interferers"}`;
  const playingStem = playingId?.startsWith(`${item.id}:`)
    ? playingId.slice(item.id.length + 1)
    : null;
  const playingLabel = STEM_ORDER.find((s) => s.key === playingStem)?.label;

  const stemOptions: PlayerStemOption[] = STEM_ORDER.flatMap(({ key, label }) => {
    const stem = stems[key];
    if (!stem?.wav) return [];
    return [{ key, label, id: `${item.id}:${key}`, src: stem.wav }];
  });

  const sonycLabels = [
    ...item.background.labels,
    ...item.interferers.flatMap((s: LabeledSource) => s.labels),
  ];
  const uniqueLabels = [...new Set(sonycLabels)];

  return (
    <article className={playingStem ? "card mix-tile playing" : "card mix-tile"}>
      <header className="card-header">
        <h2>{item.id}</h2>
        <span className={`badge badge-${tierKey}`}>{badgeText}</span>
      </header>

      <div className="spec-grid">
        {STEM_ORDER.map(({ key, label }) => {
          const stem = stems[key];
          if (!stem?.wav) return null;
          return (
            <SpecTile
              key={key}
              playId={`${item.id}:${key}`}
              label={label}
              wavUrl={stem.wav}
              specUrl={stem.spec}
              missingHint="No spectrogram — re-export catalog"
              trackMeta={{
                title: item.id,
                stemKey: key,
                stemLabel: label,
                badge: badgeText,
                stems: stemOptions,
              }}
            />
          );
        })}
      </div>

      <div className="mix-caption">
        {uniqueLabels.length ? (
          <span className="chips">
            {uniqueLabels.map((label) => (
              <span className="chip" key={label}>
                {label}
              </span>
            ))}
          </span>
        ) : (
          <span className="muted">no SONYC tags</span>
        )}
        <span className="play-status">
          {playingLabel ? `Playing: ${playingLabel}` : "Click a spectrogram to play"}
        </span>
      </div>
    </article>
  );
}
