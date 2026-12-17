import { useEffect, useRef, useState } from "react";
import { BLUR_MODE_LABELS } from "../filters/catalogFilters";
import { useSharedPlayer, type PlayerStemOption } from "../hooks/useSharedPlayer";
import SpecTile from "./SpecTile";

type BlurMode = "cascade" | "low_pass" | "mfcc";

const BLUR_MODE_OPTIONS: { value: BlurMode; label: string }[] = [
  { value: "cascade", label: BLUR_MODE_LABELS.cascade },
  { value: "low_pass", label: BLUR_MODE_LABELS.low_pass },
  { value: "mfcc", label: BLUR_MODE_LABELS.mfcc },
];
type Endpoint = "separate" | "blur" | "run_pipeline";

type ApiModel = {
  id: string;
  label: string;
  train_set: string;
  checkpoint: string;
  available: boolean;
};

type ModelsResponse = {
  models: ApiModel[];
  default: string | null;
};

type ApiResponse = {
  sr: number;
  blur_mode: string;
  model?: string;
  wavs: Record<string, string>;
  specs?: Record<string, string>;
};

type StemRow = {
  key: string;
  label: string;
  wavUrl: string;
  specUrl: string;
};

const STEM_LABEL: Record<string, string> = {
  mix: "Mix",
  voice_est: "Voice",
  background_est: "Background",
  blurred_voice: "Blurred voice",
  anonymized_mix: "Anonymized",
};

const STEM_ORDER = [
  "mix",
  "voice_est",
  "background_est",
  "blurred_voice",
  "anonymized_mix",
] as const;

const API_HINT = `python scripts/api/serve.py \\
  --models-config configs/models.yaml`;

function b64ToObjectUrl(b64: string, mime: string): string {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return URL.createObjectURL(new Blob([bytes], { type: mime }));
}

function orderStems(keys: string[]): string[] {
  const rank = new Map(STEM_ORDER.map((key, index) => [key, index]));
  return [...keys].sort((a, b) => {
    const ra = rank.get(a as (typeof STEM_ORDER)[number]) ?? 99;
    const rb = rank.get(b as (typeof STEM_ORDER)[number]) ?? 99;
    if (ra !== rb) return ra - rb;
    return a.localeCompare(b);
  });
}

function ImportResultGrid({ stems }: { stems: StemRow[] }) {
  const { playingId } = useSharedPlayer();
  const playing = stems.find((stem) => playingId === `import:${stem.key}`);
  const stemOptions: PlayerStemOption[] = stems.map((stem) => ({
    key: stem.key,
    label: stem.label,
    id: `import:${stem.key}`,
    src: stem.wavUrl,
  }));

  return (
    <div className="import-result">
      <div className="spec-grid import-spec-grid">
        {stems.map((stem) => (
          <SpecTile
            key={stem.key}
            playId={`import:${stem.key}`}
            label={stem.label}
            wavUrl={stem.wavUrl}
            specUrl={stem.specUrl}
            trackMeta={{
              title: "Import",
              stemKey: stem.key,
              stemLabel: stem.label,
              stems: stemOptions,
            }}
          />
        ))}
      </div>
      <p className="play-status">
        {playing ? `Playing: ${playing.label}` : "Click a spectrogram to play"}
      </p>
    </div>
  );
}

export default function ImportPanel() {
  const [file, setFile] = useState<File | null>(null);
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [blurMode, setBlurMode] = useState<BlurMode>("cascade");
  const [busy, setBusy] = useState<Endpoint | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stems, setStems] = useState<StemRow[]>([]);
  const [hasSpecs, setHasSpecs] = useState(false);
  const [models, setModels] = useState<ApiModel[]>([]);
  const [modelId, setModelId] = useState<string>("");
  const [modelsError, setModelsError] = useState<string | null>(null);
  const stemUrls = useRef<string[]>([]);

  useEffect(() => {
    return () => {
      if (originalUrl) URL.revokeObjectURL(originalUrl);
      stemUrls.current.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [originalUrl]);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/models")
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return (await response.json()) as ModelsResponse;
      })
      .then((data) => {
        if (cancelled) return;
        const available = (data.models ?? []).filter((m) => m.available);
        setModels(available);
        const preferred =
          (data.default && available.some((m) => m.id === data.default) ? data.default : null) ??
          available[0]?.id ??
          "";
        setModelId(preferred);
        setModelsError(available.length ? null : "No available models (missing checkpoints).");
      })
      .catch(() => {
        if (cancelled) return;
        setModels([]);
        setModelId("");
        setModelsError(`API is not running. Start it with:\n${API_HINT}`);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function revokeStems() {
    stemUrls.current.forEach((url) => URL.revokeObjectURL(url));
    stemUrls.current = [];
  }

  function onFile(next: File | null) {
    if (originalUrl) URL.revokeObjectURL(originalUrl);
    revokeStems();
    setStems([]);
    setHasSpecs(false);
    setError(null);
    setFile(next);
    setOriginalUrl(next ? URL.createObjectURL(next) : null);
  }

  async function run(endpoint: Endpoint) {
    if (!file) {
      setError("Choose an audio file first.");
      return;
    }
    setBusy(endpoint);
    setError(null);
    const form = new FormData();
    form.append("audio", file);
    form.append("blur_mode", blurMode);
    form.append("include_specs", "true");
    if (endpoint !== "blur" && modelId) {
      form.append("model", modelId);
    }
    try {
      const response = await fetch(`/api/${endpoint}`, { method: "POST", body: form });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const body = (await response.json()) as { detail?: unknown };
          if (typeof body.detail === "string") detail = body.detail;
          else if (body.detail) detail = JSON.stringify(body.detail);
        } catch {
          /* ignore */
        }
        throw new Error(detail);
      }
      const data = (await response.json()) as ApiResponse;
      revokeStems();
      const specs = data.specs ?? {};
      const keys = orderStems(Object.keys(data.wavs ?? {}));
      const next: StemRow[] = keys.map((key) => {
        const wavUrl = b64ToObjectUrl(data.wavs[key], "audio/wav");
        const specB64 = specs[key];
        const specUrl = specB64 ? b64ToObjectUrl(specB64, "image/png") : "";
        return {
          key,
          label: STEM_LABEL[key] ?? key,
          wavUrl,
          specUrl,
        };
      });
      stemUrls.current = next.flatMap((item) =>
        item.specUrl ? [item.wavUrl, item.specUrl] : [item.wavUrl],
      );
      setHasSpecs(next.some((item) => Boolean(item.specUrl)));
      setStems(next);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const down =
        message === "Failed to fetch" || message.includes("NetworkError") || message.includes("ECONNREFUSED");
      setError(
        down
          ? `API is not running. Start it with:\n${API_HINT}`
          : message,
      );
      setStems([]);
      setHasSpecs(false);
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="import-panel">
      <div className="import-controls">
        <label className="import-field">
          Audio file
          <input
            type="file"
            accept="audio/*,.wav,.flac,.ogg,.mp3,.m4a"
            onChange={(event) => onFile(event.target.files?.[0] ?? null)}
          />
        </label>
        <label className="import-field">
          Separator model
          <select
            value={modelId}
            onChange={(event) => setModelId(event.target.value)}
            disabled={!models.length}
          >
            {models.length === 0 ? <option value="">(none available)</option> : null}
            {models.map((model) => (
              <option key={model.id} value={model.id}>
                {model.label}
              </option>
            ))}
          </select>
        </label>
        <label className="import-field">
          Blur mode
          <select value={blurMode} onChange={(event) => setBlurMode(event.target.value as BlurMode)}>
            {BLUR_MODE_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {modelsError && !models.length ? (
        <section className="empty">
          <h2>Models unavailable</h2>
          <pre>
            <code>{modelsError}</code>
          </pre>
        </section>
      ) : null}

      <div className="import-actions">
        <button
          type="button"
          className="action"
          disabled={busy !== null || !modelId}
          onClick={() => void run("separate")}
        >
          {busy === "separate" ? "Separating…" : "Separate"}
        </button>
        <button type="button" className="action" disabled={busy !== null} onClick={() => void run("blur")}>
          {busy === "blur" ? "Blurring…" : "Blur"}
        </button>
        <button
          type="button"
          className="action"
          disabled={busy !== null || !modelId}
          onClick={() => void run("run_pipeline")}
        >
          {busy === "run_pipeline" ? "Running…" : "Run pipeline"}
        </button>
      </div>

      {file ? <p className="count">{file.name}</p> : <p className="count">No file selected</p>}

      {error ? (
        <section className="empty">
          <h2>Could not process audio</h2>
          <pre>
            <code>{error}</code>
          </pre>
        </section>
      ) : null}

      {!stems.length && originalUrl ? (
        <div className="players import-players">
          <label className="player">
            Original
            <audio controls preload="metadata" src={originalUrl} />
          </label>
        </div>
      ) : null}

      {stems.length && hasSpecs ? <ImportResultGrid stems={stems} /> : null}

      {stems.length && !hasSpecs ? (
        <div className="players import-players">
          {stems.map((stem) => (
            <label className="player" key={stem.key}>
              {stem.label}
              <audio controls preload="metadata" src={stem.wavUrl} />
            </label>
          ))}
        </div>
      ) : null}
    </section>
  );
}
