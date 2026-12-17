import { useSharedPlayer, type PlayerTrackMeta } from "../hooks/useSharedPlayer";

export type SpecTileProps = {
  playId: string;
  label: string;
  wavUrl: string;
  specUrl?: string;
  missingHint?: string;
  trackMeta?: PlayerTrackMeta;
};

export default function SpecTile({
  playId,
  label,
  wavUrl,
  specUrl = "",
  missingHint = "No spectrogram",
  trackMeta,
}: SpecTileProps) {
  const { playingId, toggle } = useSharedPlayer();
  const active = playingId === playId;
  const hasSpec = Boolean(specUrl);

  return (
    <button
      type="button"
      className={[
        "spec-tile",
        active ? "active" : "",
        hasSpec ? "" : "missing-spec",
      ]
        .filter(Boolean)
        .join(" ")}
      onClick={() =>
        toggle(playId, wavUrl, {
          title: trackMeta?.title ?? playId.split(":")[0] ?? playId,
          stemKey: trackMeta?.stemKey,
          stemLabel: trackMeta?.stemLabel ?? label,
          badge: trackMeta?.badge,
          stems: trackMeta?.stems,
        })
      }
      aria-pressed={active}
      title={`Play ${label}`}
    >
      {hasSpec ? (
        <img src={specUrl} alt={`${label} spectrogram`} loading="lazy" />
      ) : (
        <span className="muted">{missingHint}</span>
      )}
      <span className="spec-label">{label}</span>
    </button>
  );
}
