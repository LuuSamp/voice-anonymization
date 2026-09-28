"""Unit tests for pure evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.evaluation.core.signals import align, background_from_mix
from src.evaluation.core.stft import StftParams
from src.evaluation.metrics.bss import bss_two_source_voice_background
from src.evaluation.metrics.classification import macro_auprc, micro_f1
from src.evaluation.metrics.ibm import ibm_bss_metrics
from src.evaluation.metrics.text import transcript_similarity


def test_transcript_similarity_identical():
    ref = "sort of magic touchstone by which they are saved"
    assert transcript_similarity(ref, ref) == 1.0


def test_transcript_similarity_partial():
    ref = "hello world today"
    hyp = "hello blurred"
    sim = transcript_similarity(ref, hyp)
    assert 0.0 < sim < 1.0


def test_align_pads_shorter_signal():
    a = np.ones(10, dtype=np.float32)
    b = np.ones(5, dtype=np.float32)
    aa, bb = align(a, b)
    assert aa.shape == bb.shape == (10,)
    assert np.allclose(bb[:5], 1.0)
    assert np.allclose(bb[5:], 0.0)


def test_background_from_mix():
    mix = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    voice = np.array([0.5, 1.0, 1.5], dtype=np.float32)
    bg = background_from_mix(mix, voice)
    assert np.allclose(bg, [0.5, 1.0, 1.5])


def test_ibm_beats_noisy_estimate():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    voice = 0.5 * np.sin(2 * np.pi * 440 * t)
    bg = 0.3 * np.sin(2 * np.pi * 120 * t)
    mix = voice + bg
    noisy_est = voice + 0.2 * np.random.default_rng(0).standard_normal(sr).astype(np.float32)

    ibm = ibm_bss_metrics(mix, voice, bg, StftParams(sr=sr))
    noisy = bss_two_source_voice_background(voice, bg, noisy_est, background_from_mix(mix, noisy_est))

    assert ibm["ibm_voice_sdr"] >= noisy["voice_sdr"]


def test_micro_f1_perfect_prediction():
    y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_score = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert micro_f1(y_true, y_score) == 1.0
    assert macro_auprc(y_true, y_score) == 1.0


def test_resolve_legacy_manifest_paths():
    from src.evaluation.adapters.paths import resolve_manifest_path

    repo = Path(__file__).resolve().parents[1]
    stale = (
        repo
        / "data/mixes_train/train/mix_000000.wav"
    )
    resolved = resolve_manifest_path(stale, repo_root=repo)
    expected = repo / "data/synthetic/mixes_train/train/mix_000000.wav"
    if expected.is_file():
        assert resolved == expected.resolve()


def test_parse_source_count_tier():
    from src.evaluation.adapters.manifest import parse_source_count_tier, row_metadata

    assert parse_source_count_tier({"source_count_tier": "Dense"}) == "dense"
    assert parse_source_count_tier({"n_interferers": "3"}) == "moderate"
    assert parse_source_count_tier({"n_interferers": "99"}) is None
    meta = row_metadata(
        {
            "source_count_tier": "sparse",
            "n_interferers": "1",
            "speech_source": "foreground/speech/id00001/utt.wav",
        }
    )
    assert meta["source_count_tier"] == "sparse"
    assert meta["n_interferers"] == 1
    assert meta["speaker_id"] == "id00001"


def test_speech_coverage_perfect():
    from src.evaluation.metrics.speech_detection import mask_from_intervals, speech_coverage

    ref = mask_from_intervals([(0.0, 1.0)], n_frames=100, frame_hop_s=0.01)
    pred = mask_from_intervals([(0.0, 1.0)], n_frames=100, frame_hop_s=0.01)
    assert speech_coverage(ref, pred) == 1.0


def test_speech_coverage_partial():
    from src.evaluation.metrics.speech_detection import mask_from_intervals, speech_coverage

    ref = mask_from_intervals([(0.0, 1.0)], n_frames=100, frame_hop_s=0.01)
    pred = mask_from_intervals([(0.0, 0.5)], n_frames=100, frame_hop_s=0.01)
    assert abs(speech_coverage(ref, pred) - 0.5) < 1e-9


def test_speech_coverage_empty_ref():
    from src.evaluation.metrics.speech_detection import speech_coverage
    import math

    ref = np.zeros(10, dtype=bool)
    pred = np.ones(10, dtype=bool)
    assert math.isnan(speech_coverage(ref, pred))


def test_load_speech_intervals_from_jams(tmp_path: Path):
    from src.evaluation.adapters.jams_speech import load_speech_intervals, resolve_jams_path

    jams = {
        "annotations": [
            {
                "namespace": "scaper",
                "data": [
                    {
                        "time": 0.0,
                        "duration": 10.0,
                        "value": {"role": "background", "label": "urban"},
                    },
                    {
                        "time": 1.5,
                        "duration": 2.0,
                        "value": {"role": "foreground", "label": "speech"},
                    },
                    {
                        "time": 4.0,
                        "duration": 1.0,
                        "value": {"role": "foreground", "label": "interferer"},
                    },
                ],
            }
        ]
    }
    path = tmp_path / "mix_000000.jams"
    path.write_text(json.dumps(jams), encoding="utf-8")
    intervals = load_speech_intervals(path)
    assert intervals == [(1.5, 3.5)]

    mix = tmp_path / "mix_000000.wav"
    mix.write_bytes(b"")
    jams_dir = tmp_path / "jams"
    jams_dir.mkdir()
    (jams_dir / "mix_000000.jams").write_text(json.dumps(jams), encoding="utf-8")
    assert resolve_jams_path(mix) == (jams_dir / "mix_000000.jams").resolve()


def test_evaluate_speech_presence_coverage():
    from src.evaluation.blur_evaluation import AnonymizationStages, evaluate_speech_presence
    from src.evaluation.protocols.stubs import FixedSpeechDetector

    sr = 16000
    n = sr * 2
    silence = np.zeros(n, dtype=np.float32)
    stages = AnonymizationStages(
        mix=silence,
        isolated_voice=silence,
        blurred_voice=silence,
        background=silence,
        resynthesis=silence,
        sr=sr,
        speech_intervals=[(0.0, 1.0)],
    )
    detector = FixedSpeechDetector([(0.0, 0.5)])
    scores = evaluate_speech_presence(stages, detector, stage_names=("blurred_voice",))
    assert abs(scores.stage_coverage["blurred_voice"] - 0.5) < 1e-6


def test_parse_trans_txt(tmp_path: Path):
    from src.evaluation.adapters.librispeech import parse_trans_txt

    path = tmp_path / "123-456.trans.txt"
    path.write_text(
        "123-456-0000 HELLO WORLD\n123-456-0001 SECOND LINE HERE\n",
        encoding="utf-8",
    )
    parsed = parse_trans_txt(path)
    assert parsed["123-456-0000"] == "HELLO WORLD"
    assert parsed["123-456-0001"] == "SECOND LINE HERE"


def test_iter_librispeech_utterances(tmp_path: Path):
    from src.evaluation.adapters.librispeech import iter_librispeech_utterances
    import soundfile as sf

    chapter = tmp_path / "test-clean" / "1" / "2"
    chapter.mkdir(parents=True)
    (chapter / "1-2.trans.txt").write_text("1-2-0000 HELLO THERE\n", encoding="utf-8")
    wav = chapter / "1-2-0000.wav"
    sf.write(wav, np.zeros(1600, dtype=np.float32), 16000)

    rows = list(iter_librispeech_utterances(tmp_path, subset="test-clean"))
    assert len(rows) == 1
    assert rows[0]["utt_id"] == "1-2-0000"
    assert rows[0]["transcript"] == "HELLO THERE"
    assert rows[0]["path"] == wav.resolve()


def test_stages_from_raw_utterance_blurs():
    from src.evaluation.adapters.librispeech import stages_from_raw_utterance

    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    audio = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    stages = stages_from_raw_utterance(audio, sr, "HELLO WORLD", blur_mode="low_pass")
    assert stages.reference_transcript == "HELLO WORLD"
    assert stages.mix.shape == stages.isolated_voice.shape
    assert stages.blurred_voice.shape[0] == stages.mix.shape[0]
    assert np.allclose(stages.resynthesis, stages.blurred_voice)
    assert not np.allclose(stages.blurred_voice, stages.mix)


def test_google_asr_backend_mocked(monkeypatch):
    import io
    import sys
    import types

    from src.evaluation.adapters.asr import GoogleASRBackend, _pcm16_to_wav_bytes

    class _FakeUnknown(Exception):
        pass

    class _FakeRequest(Exception):
        pass

    class _FakeRecognizer:
        def record(self, source):
            return object()

        def recognize_google(self, audio_data, **kwargs):
            return "hello world"

    class _FakeAudioFile:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    fake_sr = types.ModuleType("speech_recognition")
    fake_sr.UnknownValueError = _FakeUnknown
    fake_sr.RequestError = _FakeRequest
    fake_sr.Recognizer = _FakeRecognizer
    fake_sr.AudioFile = _FakeAudioFile
    monkeypatch.setitem(sys.modules, "speech_recognition", fake_sr)

    backend = GoogleASRBackend.__new__(GoogleASRBackend)
    backend.language = "en-US"
    backend.api_key = None
    backend.target_sr = 16000

    y = np.zeros(1600, dtype=np.float32)
    assert backend.transcribe(y, 16000) == "hello world"

    # WAV helper still works
    pcm16 = (np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    assert len(_pcm16_to_wav_bytes(pcm16, 16000)) > 44
    assert isinstance(io.BytesIO(_pcm16_to_wav_bytes(pcm16, 16000)).getvalue(), bytes)
