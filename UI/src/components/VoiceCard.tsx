import { useRef } from "react";
import type { VoiceItem } from "../types";

export default function VoiceCard({ item }: { item: VoiceItem }) {
  const originalRef = useRef<HTMLAudioElement>(null);
  const anonymizedRef = useRef<HTMLAudioElement>(null);

  return (
    <article className="card">
      <header className="card-header">
        <h2>{item.id}</h2>
        {item.speaker_id ? <span className="badge">Speaker {item.speaker_id}</span> : null}
      </header>
      {item.transcript ? <p className="transcript">{item.transcript}</p> : null}
      <div className="players">
        <label className="player">
          Original
          <audio
            ref={originalRef}
            controls
            preload="metadata"
            src={item.original}
            onPlay={() => anonymizedRef.current?.pause()}
          />
        </label>
        <label className="player">
          Anonymized
          <audio
            ref={anonymizedRef}
            controls
            preload="metadata"
            src={item.anonymized}
            onPlay={() => originalRef.current?.pause()}
          />
        </label>
      </div>
    </article>
  );
}
