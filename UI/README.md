# Listening UI

React app to listen to and inspect anonymization outputs. Not a product dashboard.

## Tabs

| Tab | What it shows |
|-----|----------------|
| **Mixes** | Source-count spectrogram grid (mix / anonymized / voice / background). Click a spectrogram to play. |
| **Difficulty** | Scatter of mixes by residual-error layout (PCA default; UMAP-8 / UMAP-15 if exported) or by BSS metrics. Lasso-select cards under the plot. |
| **Voices** | Clean LibriSpeech vs blur-only (no U-Net, no background). |
| **Import** | Upload one file; live FastAPI separate / blur / pipeline. |

### Filter chrome (Mixes / Difficulty)

Shared `CatalogFilterBar`:

- **Separator model** — which trained separator’s *exports* you browse (not blur). Friendly labels such as “SNR-trained U-Net” / “Source-count-trained U-Net”.
- **Scene density** — All / Sparse (1 interferer) / Moderate (3) / Dense (6).
- **Status line** — e.g. `N mixes · SNR-trained U-Net · blur: cascade` (blur is a readout only).

Difficulty adds **Map view** (Error map | Metrics) and shows **Projection** or **Axes** for the active view only. Voices has no model/tier filters. Import keeps the blur `<select>` with friendly option labels; values stay `cascade` | `low_pass` | `mfcc`.

Mixes, Difficulty, and Voices read static JSON under `UI/public/`. Import calls the API.

## Run

Generate eval mixes (source-count and/or SNR) and at least one U-Net checkpoint first (root README). Then:

```bash
python scripts/pipeline/generate_ui_samples.py --data-generation both

cd UI && npm install && npm run dev
```

Default `--data-generation both` regenerates UI stems for SNR + source-count manifests for all models in `configs/models.yaml`, skips existing stems, and exports `difficulty.json` joined against both pair CSVs (`--max-per-tier 20`, `--max-voices 20`). Use `--data-generation source_count` or `--data-generation snr` for one axis, `--no-skip-existing` to force re-separate, `--no-export-difficulty` to skip the scatter catalog, or `--model <id>` to restrict to one model. Missing spectrogram PNGs are still rebuilt when stems are reused. Voices stay under `ui_samples/voices/`.

On Mixes and Difficulty, use the **Data generation** toggle (source count vs SNR) alongside the model toggle; tier chips swap with the active generation method.

The API is only for the Import tab:

```bash
python scripts/api/serve.py
```

Vite proxies `/api` to `http://127.0.0.1:8000`. Without the server, Import fails and the other tabs still work.

Without a catalog the Mixes / Voices / Difficulty tabs show an empty state and the generate command.

## Data written by the exporter

```text
scripts/pipeline/generate_ui_samples.py
  → data/processed/ui_samples/models/{model_id}/…   (wavs + specs)
  → data/processed/ui_samples/voices/…              (blur-only)
  → UI/public/catalog.json
  → UI/public/audio/models/{model_id}/… + audio/voices/…

scripts/evaluation/export_difficulty_catalog.py
  → joins catalog + eval_pairs_sources_all.csv (+ eval_pairs_all.csv for SNR) + voice_est stems
  → UI/public/difficulty.json
```

`*.wav` and the two JSON catalogs are gitignored.

### `catalog.json`

- `models[]` — `{ id, label, train_set }`
- `items[]` — mixes with `model`, `data_generation` (`source_count` | `snr`), `tier`, `n_interferers` (source-count) or SNR tier labels, SONYC `background` / `interferers`, and `stems` (`mix`, `voice_est`, `background_est`, `anonymized`). Each stem is `{ wav, spec }` under `/audio/models/{model_id}/…`
- `voices[]` — `{ id, original, anonymized, transcript, speaker_id }` (shared; no model)

### `difficulty.json` (schema_version 1)

- `defaults` — `{ x: "emb_x", y: "emb_y", color: "tier" }` when embeddings are present
- `axes` — feature id → `{ label, unit, better? }`
- `embedding` — `{ available, dim, model_id, projection, fit, projections }`. Default embedder is **128-d** `residual_logmel_stats_v2`
- `samples[]` — `{ id, model, data_generation, tier, features, embedding }`
- `clusters[]` — means by `(model, tier)`

Useful flags: `--no-embedding`, `--no-umap`, `--reproject` (rewrite coords from stored vectors), `--embedder residual_logmel_v1` (legacy 64-d). Compare geometries with `scripts/evaluation/diagnose_residual_embeddings.py`. Formulas: [`docs/math/residual-embeddings.md`](../docs/math/residual-embeddings.md).

## Import API

`GET /models`, `POST /separate`, `POST /blur`, `POST /run_pipeline`. Form fields: `audio`, optional `blur_mode`, optional `model`, optional `include_specs` (default false). The Import tab sends `include_specs=true`.

Responses include `sr`, `blur_mode`, and `wavs` (base64). Keys:

| Endpoint | `wavs` keys |
|----------|-------------|
| `/separate` | `mix`, `voice_est`, `background_est` |
| `/blur` | `mix`, `blurred_voice` |
| `/run_pipeline` | `mix`, `voice_est`, `background_est`, `blurred_voice`, `anonymized_mix` |

With `include_specs=true`, `specs` uses the same keys (PNG). `/blur` does not load a U-Net.

## Design notes

- Mixes: spectrograms first, then listen. One shared audio element; click = play/pause. No native `<audio controls>` on Mixes (or on Import when specs are present).
- Metrics stay on Difficulty, not on Mix spectrogram tiles.
- Spectrograms use `spec_png_bytes` / `save_spec_png` in `src/source_separation/audioset_preprocess.py` (same STFT as `notebooks/unet_audioset_dashboard.ipynb`).

## Key files

| Path | Role |
|------|------|
| `UI/src/App.tsx` | Tabs, Mixes filters, catalog load |
| `UI/src/filters/catalogFilters.ts` | Friendly labels, tier maps, status line helpers |
| `UI/src/components/filters/CatalogFilterBar.tsx` | Shared model / density / status chrome |
| `UI/src/difficulty/DifficultyPanel.tsx` | Difficulty tab |
| `UI/src/difficulty/DifficultyViewControls.tsx` | Map view + Projection or Axes |
| `UI/src/difficulty/ScatterPlot.tsx` | Scatter + lasso |
| `UI/src/components/MixCard.tsx` | Spectrogram tile |
| `UI/src/components/ImportPanel.tsx` | Upload + API |
| `UI/vite.config.ts` | `/api` proxy |
| `scripts/pipeline/generate_ui_samples.py` | Catalog exporter |
| `scripts/evaluation/export_difficulty_catalog.py` | Difficulty catalog |
| `scripts/api/serve.py` / `src/api/app.py` | FastAPI |
