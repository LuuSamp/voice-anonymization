# Voice anonymization

Research code for urban-scene voice anonymization: separate speech from background, blur the voice, then remix. The method follows [Cohen-Hadria et al., 2019](https://markcartwright.com/files/cohen-hadria2019voiceanonymization.pdf). This repository ships **code and configs**, not audio or pretrained weights.

Run every command from the repository root.

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate # Linux/macOS
.venv\Scripts\activate # Windows
pip install -r requirements.txt
```

[Scaper](https://github.com/justinsalamon/scaper) needs FFmpeg:

```bash
sudo pacman -S ffmpeg              # Arch / Manjaro
sudo apt install ffmpeg            # Debian / Ubuntu
brew install ffmpeg                # macOS
```

If you are installing Scaper on Windows, you will also need SoX. Check the [Scaper documentation](https://scaper.readthedocs.io/en/latest/installation.html) ([https://scaper.readthedocs.io/en/latest/installation.html](https://scaper.readthedocs.io/en/latest/installation.html)).

## Data

Download these datasets and extract them under `datasets/` so these paths exist:


| Corpus                      | Extract to                                                                         | Source                                                                                           |
| --------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| SONYC-UST                   | `datasets/sonyc-v1-dataset/` (`annotations.csv`, `audio-dev/`, `audio-eval/`)      | [Zenodo 3692954](https://zenodo.org/records/3692954)                                             |
| VoxCeleb1 (Kaggle WAV pack) | `datasets/voxceleb1-audio-wav-files-for-india-celebrity/` (`vox1_meta.csv` + WAVs) | [Kaggle](https://www.kaggle.com/datasets/gaurav41/voxceleb1-audio-wav-files-for-india-celebrity) |
| LibriSpeech (Voices tab)    | `datasets/LibriSpeech/test-clean/`                                                 | [OpenSLR 12](https://www.openslr.org/12)                                                         |


```bash
python scripts/check_datasets.py
```

Optional AudioSet clips: `python scripts/data_preparation/download_audio_set.py` (needs `yt-dlp` and FFmpeg).

## Run

Builds both train sets the listening UI needs (SNR and source-count), trains both models, then writes the static Mixes / Difficulty / Voices catalog.

```bash
python scripts/prepare.py
python scripts/train.py
python scripts/pipeline/generate_ui_samples.py

cd UI && npm install && npm run dev
```

Default prepare uses the full train set and 20 mixes per eval tier.

Single data-generation prepare, step CLIs, and path tables: `[docs/STRUCTURE.md](docs/STRUCTURE.md)`.

### Import (optional)

Mixes, Difficulty, and Voices are static files. Start the API only if you want the Import tab (upload + live separate / blur / pipeline):

```bash
python scripts/api/serve.py
```

Vite proxies `/api` to `http://127.0.0.1:8000`. Without the server, Import fails and the other tabs still work.

## Layout

```text
src/           data_preparation, source_separation, voice_blurring, pipeline, evaluation, api
scripts/       same concerns; run these (they add the repo root to PYTHONPATH)
configs/       soundbank JSON, train_sets.yaml, models.yaml
data/          synthetic mixes and processed pair CSVs (generated)
datasets/      downloaded corpora + built soundbanks (not in git)
checkpoints/   trained U-Net weights (not in git)
notebooks/     inspection after data and checkpoints exist
UI/            listening app
docs/          STRUCTURE.md, math notes
```



## References

- M. Cohen-Hadria et al., “Voice anonymization in urban sound recordings” ([PDF](https://markcartwright.com/files/cohen-hadria2019voiceanonymization.pdf))
- A. Jansson et al., “Singing voice separation with deep U-Net convolutional networks” ([ISMIR 2017](https://archives.ismir.net/ismir2017/paper/000171.pdf))

