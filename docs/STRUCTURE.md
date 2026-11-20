# Repository structure

Paths are relative to the repo root. The landing path is the recipe scripts in the root [`README.md`](../README.md). This page is the step CLIs and artifact table.

## Tree

```text
.
|-- src/
|   |-- data_preparation/   # Scaper soundbank + mix generation (SNR + source-count)
|   |-- source_separation/  # VoiceSeparationUNet, STFT, inference
|   |-- voice_blurring/     # MFCC / low-pass / cascade blur
|   |-- pipeline/           # separate → blur → remix
|   |-- evaluation/         # metrics, features, adapters
|   `-- api/                # FastAPI (Import tab)
|-- scripts/                # Recipes (prepare.py, train.py, check_datasets.py) + step CLIs
|-- configs/                # soundbank JSON, train_sets.yaml, models.yaml
|-- data/
|   |-- raw/
|   |-- synthetic/          # Scaper mixes
|   `-- processed/          # pair CSVs, stems, ui_samples
|-- checkpoints/            # trained weights (gitignored)
|-- results/                # eval CSVs (gitignored)
|-- datasets/               # corpora + soundbanks (gitignored)
|-- notebooks/
|-- UI/                     # React listening app
`-- docs/
    |-- STRUCTURE.md
    `-- math/               # residual-embeddings.md
```

## SNR vs source-count artifacts

| Concern | Soundbank | Mixes | Pair CSVs | Voice stems |
|---------|-----------|-------|-----------|-------------|
| SNR train | `datasets/soundbanks/cohen_hadria/` | `data/synthetic/mixes_train/` | `data/processed/unet/train_pairs.csv` | `voice_stems/` |
| SNR eval | `datasets/soundbanks/cohen_hadria_eval/` | `mixes_eval_{low,medium,high}/` | `eval_pairs_{tier}.csv`, `eval_pairs_all.csv` | `eval_voice_stems_{tier}/` |
| Source-count train | `…/cohen_hadria_source_count_train/` (SONYC train) | `mixes_sources_train_{tier}/` | `train_pairs_sources.csv` (+ per-tier CSVs) | `voice_stems_sources_train_{tier}/` (one dir per tier) |
| Source-count eval | `…/cohen_hadria_source_count/` (SONYC test) | `mixes_sources_{sparse,moderate,dense}/` | `eval_pairs_sources_{tier}.csv`, `eval_pairs_sources_all.csv` | `eval_voice_stems_sources_{tier}/` |

SNR varies speech-vs-scene level. Source-count keeps SNR fixed (default medium) and varies interferer count. `python scripts/prepare.py` builds both data-generation recipes (default) and concatenates per-tier pair CSVs (`concat_csvs` in `scripts/_common.py`). Default mix caps: full SNR train (uncapped), 700 source-count mixes per train tier, 20 mixes per eval tier. `--max-mixes N` caps train and eval. Opt-in: `--data-generation snr` or `--data-generation source_count`; `--split train|eval|all`; `--skip-existing` to rerun.

## Recipes

```bash
python scripts/check_datasets.py
python scripts/prepare.py
python scripts/train.py
python scripts/pipeline/generate_ui_samples.py
```

`prepare.py` calls the step CLIs below via `main(argv=…)`. `train.py` trains every named set in [`configs/train_sets.yaml`](../configs/train_sets.yaml). Restrict one model with `python scripts/source_separation/train_unet.py --train-set <id>`.

## Step CLIs

Soundbanks (SONYC split differs; do not reuse one bank for both train and eval):

```bash
python scripts/data_preparation/build_soundbank.py \
  --out datasets/soundbanks/cohen_hadria \
  --config configs/cohen_hadria_soundbank.json

python scripts/data_preparation/build_soundbank.py \
  --out datasets/soundbanks/cohen_hadria_eval \
  --config configs/cohen_hadria_eval_soundbank.json

python scripts/data_preparation/build_soundbank.py \
  --out datasets/soundbanks/cohen_hadria_source_count_train \
  --config configs/cohen_hadria_source_count_train_soundbank.json

python scripts/data_preparation/build_soundbank.py \
  --out datasets/soundbanks/cohen_hadria_source_count \
  --config configs/cohen_hadria_source_count_soundbank.json
```

SNR mixes. Presets (`train`, `eval`, `overlay`) set event layout; SNR is `--snr-min`/`--snr-max` or `--snr-tier low|medium|high` (−19.1…−3.5, −3.5…0, 0…7.4 dB). Recipe train SNR is −19.1…7.4 dB, capped at 1500 mixes.

```bash
python scripts/data_preparation/generate_soundscapes.py \
  --preset train --snr-min -19.1 --snr-max 7.4 --max-mixes 1500 \
  --soundbank datasets/soundbanks/cohen_hadria \
  --out-dir data/synthetic/mixes_train

python scripts/data_preparation/build_unet_pairs.py \
  --train-manifest data/synthetic/mixes_train/manifest_train.csv \
  --pairs-manifest-out data/processed/unet/train_pairs.csv \
  --stems-dir data/processed/unet/voice_stems
```

Source-count mixes keep one speech target and vary N non-speech interferers at a fixed SNR (default 0 dB). Tiers: sparse=1, moderate=3, dense=6. Use a per-tier `--stems-dir`. Recipe defaults: 700 mixes per train tier, 20 per eval tier.

```bash
python scripts/data_preparation/generate_source_count_soundscapes.py \
  --source-count-tier sparse --snr-min 0 --snr-max 0 --max-mixes 700 \
  --soundbank datasets/soundbanks/cohen_hadria_source_count_train \
  --out-dir data/synthetic/mixes_sources_train_sparse
```

## Train sets and served models

- [`configs/train_sets.yaml`](../configs/train_sets.yaml) — `snr_cohen_hadria`, `source_count` → pair CSV + default checkpoint dir.
- [`configs/models.yaml`](../configs/models.yaml) — `unet_snr`, `unet_sources` → checkpoint path, train set, UI label.

```bash
python scripts/train.py
python scripts/source_separation/train_unet.py --train-set <id>
python scripts/api/serve.py
```

| Directory | Train set | Registry id |
|-----------|-----------|-------------|
| `checkpoints/unet_run1/` | `snr_cohen_hadria` | `unet_snr` |
| `checkpoints/unet_sources_run1/` | `source_count` | `unet_sources` |

Same `VoiceSeparationUNet` and STFT; only the training pairs differ.

## UI samples

```text
data/processed/ui_samples/
  models/{model_id}/{clip_id}/   # mix stems + specs
  voices/{utt_id}/               # blur-only; shared across models

UI/public/audio/
  models/{model_id}/{clip_id}/...
  voices/{utt_id}/...
```

`python scripts/pipeline/generate_ui_samples.py` writes `UI/public/catalog.json` (all registry models, skip-existing, difficulty export on by default) and symlinks under `UI/public/audio/`. `export_difficulty_catalog.py` can still write `UI/public/difficulty.json` on its own. Those JSON files and the audio are gitignored. Restrict one model with `--model <id>`; force re-separate with `--no-skip-existing`.

Math for residual embeddings: [`docs/math/residual-embeddings.md`](math/residual-embeddings.md).

## Pointers

- Listening UI: [`UI/README.md`](../UI/README.md)
