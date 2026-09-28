import { useSharedPlayer } from "../hooks/useSharedPlayer";

export type SpecTileProps = {
  playId: string;
  label: string;
  wavUrl: string;
  specUrl?: string;
  missingHint?: string;
};

export default function SpecTile({
  playId,
  label,
  wavUrl,
  specUrl = "",
  missingHint = "No spectrogram",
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
      onClick={() => toggle(playId, wavUrl)}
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
