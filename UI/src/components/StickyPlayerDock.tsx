import { useSharedPlayer } from "../hooks/useSharedPlayer";

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export default function StickyPlayerDock() {
  const {
    playingId,
    meta,
    isPlaying,
    currentTime,
    duration,
    volume,
    muted,
    play,
    pause,
    seek,
    setVolume,
    setMuted,
    playStemKey,
  } = useSharedPlayer();

  const title = meta?.title ?? (playingId ? playingId.split(":")[0] : "No clip selected");
  const subtitle = meta?.stemLabel
    ? meta.badge
      ? `${meta.stemLabel} · ${meta.badge}`
      : meta.stemLabel
    : meta?.badge ?? (playingId ? "Click a spectrogram to play" : "Idle");
  const stems = meta?.stems ?? [];
  const canTransport = Boolean(meta?.stems?.length || playingId);

  return (
    <footer className="player-dock" aria-label="Audio player">
      <div className="player-dock-identity">
        <button
          type="button"
          className="player-dock-play"
          disabled={!canTransport && !meta}
          onClick={() => (isPlaying ? pause() : play())}
          aria-label={isPlaying ? "Pause" : "Play"}
        >
          {isPlaying ? "❚❚" : "▶"}
        </button>
        <div className="player-dock-copy">
          <div className="player-dock-title">{title}</div>
          <div className="player-dock-sub">{subtitle}</div>
        </div>
      </div>

      <div className="player-dock-main">
        {stems.length > 0 ? (
          <div className="player-dock-stems" role="tablist" aria-label="Stem">
            {stems.map((stem, index) => (
              <button
                key={stem.key}
                type="button"
                role="tab"
                aria-selected={meta?.stemKey === stem.key}
                className={
                  meta?.stemKey === stem.key ? "player-dock-stem active" : "player-dock-stem"
                }
                onClick={() => playStemKey(stem.key)}
              >
                {index + 1} {stem.label}
              </button>
            ))}
          </div>
        ) : null}

        <div className="player-dock-timeline">
          <span>{formatTime(currentTime)}</span>
          <input
            type="range"
            min={0}
            max={duration > 0 ? duration : 0}
            step={0.05}
            value={Math.min(currentTime, duration || 0)}
            disabled={!duration}
            onChange={(e) => seek(Number(e.target.value))}
            aria-label="Seek"
          />
          <span>{formatTime(duration)}</span>
        </div>
      </div>

      <div className="player-dock-volume">
        <button
          type="button"
          className="player-dock-mute"
          onClick={() => setMuted(!muted)}
          aria-label={muted ? "Unmute" : "Mute"}
        >
          {muted || volume === 0 ? "Muted" : "Vol"}
        </button>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={muted ? 0 : volume}
          onChange={(e) => setVolume(Number(e.target.value))}
          aria-label="Volume"
        />
      </div>
    </footer>
  );
}
