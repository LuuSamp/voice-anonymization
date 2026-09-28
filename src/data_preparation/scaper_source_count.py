"""Scaper mixes with a fixed speech target and variable non-speech interferers.

Orthogonal to SNR-controlled generation in ``scaper_mixes``: keep one speech
event, layer N interferer events, and optionally fix SNR while sweeping N.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from src.data_preparation.scaper_mixes import (
    DEFAULT_REF_DB,
    SNR_TIERS,
    SnrRange,
    _add_background,
    _audio_duration,
    _configure_scaper,
    _snr_from_jams,
    _soundbank_audio_path,
    peak_limit,
)
from src.data_preparation.soundbank.build import list_background_wavs

SPEECH_LABEL = "speech"
INTERFERER_LABEL = "interferer"

# Exact interferer counts for clean difficulty curves.
SOURCE_COUNT_TIERS: dict[str, int] = {
    "sparse": 1,
    "moderate": 3,
    "dense": 6,
}

INTERFERER_DURATION_MIN = 0.5
INTERFERER_DURATION_MAX = 4.0

MANIFEST_FIELDS = [
    "seed",
    "mix_index",
    "mix_wav",
    "jams_path",
    "background_label",
    "background_source",
    "speech_source",
    "interferer_sources",
    "foreground_source",
    "source_count_tier",
    "n_interferers",
    "n_events",
    "duration_sec",
    "snr_tier",
    "snr_min_db",
    "snr_max_db",
    "snr_db_mean",
    "peak_normalized",
]


@dataclass(frozen=True)
class SourceCountSpec:
    n_interferers: int
    tier: str | None = None

    @classmethod
    def from_tier(cls, tier: str) -> SourceCountSpec:
        if tier not in SOURCE_COUNT_TIERS:
            raise ValueError(
                f"Unknown source-count tier {tier!r}; choose from {list(SOURCE_COUNT_TIERS)}"
            )
        return cls(n_interferers=SOURCE_COUNT_TIERS[tier], tier=tier)


def resolve_source_count(
    n_interferers: int | None,
    source_count_tier: str | None,
) -> SourceCountSpec:
    if n_interferers is not None and source_count_tier is not None:
        raise ValueError("Pass only one of n_interferers or source_count_tier")
    if n_interferers is not None:
        if n_interferers < 0:
            raise ValueError(f"n_interferers must be >= 0, got {n_interferers}")
        tier = next(
            (name for name, n in SOURCE_COUNT_TIERS.items() if n == n_interferers),
            None,
        )
        return SourceCountSpec(n_interferers=int(n_interferers), tier=tier)
    if source_count_tier is not None:
        return SourceCountSpec.from_tier(source_count_tier)
    return SourceCountSpec.from_tier("sparse")


def _require_fg_label(soundbank_root: Path, label: str) -> Path:
    label_dir = soundbank_root / "foreground" / label
    if not label_dir.is_dir():
        raise FileNotFoundError(
            f"Soundbank missing foreground/{label}/ under {soundbank_root}"
        )
    if not any(label_dir.glob("*.wav")):
        raise FileNotFoundError(f"No WAVs in {label_dir}")
    return label_dir


def _add_const_label_event(
    sc,
    *,
    label: str,
    snr: SnrRange,
    event_time: tuple,
    event_duration: tuple,
) -> None:
    sc.add_event(
        label=("const", label),
        source_file=("choose", []),
        source_time=("const", 0.0),
        event_time=event_time,
        event_duration=event_duration,
        snr=("uniform", snr.min_db, snr.max_db),
        pitch_shift=("const", 0.0),
        time_stretch=("const", 1.0),
    )


def _add_speech_event(sc, duration: float, snr: SnrRange) -> None:
    _add_const_label_event(
        sc,
        label=SPEECH_LABEL,
        snr=snr,
        event_time=("const", 0.0),
        event_duration=("const", float(duration)),
    )


def _add_interferer_events(
    sc,
    *,
    n_interferers: int,
    duration: float,
    snr: SnrRange,
    rng: np.random.Generator,
) -> None:
    for _ in range(n_interferers):
        event_dur = float(rng.uniform(INTERFERER_DURATION_MIN, INTERFERER_DURATION_MAX))
        event_dur = min(event_dur, duration)
        latest_start = max(0.0, duration - event_dur)
        _add_const_label_event(
            sc,
            label=INTERFERER_LABEL,
            snr=snr,
            event_time=("uniform", 0.0, latest_start),
            event_duration=("const", event_dur),
        )


def _sources_by_label(jam, label: str) -> list[str]:
    ann = jam.annotations.search(namespace="scaper")[0]
    return [
        obs.value.get("source_file", "")
        for obs in ann.data
        if obs.value.get("role") == "foreground" and obs.value.get("label") == label
    ]


def generate_soundscape(
    *,
    soundbank_root: Path,
    bg_label: str,
    bg_path: Path,
    source_count: SourceCountSpec,
    snr: SnrRange,
    out_mix_path: Path,
    out_jams_path: Path,
    rng: np.random.Generator,
    target_sr: int = 16000,
    ref_db: float = DEFAULT_REF_DB,
    peak_norm: bool = True,
    snr_tier: str | None = None,
) -> dict:
    """One ambient bed + one speech + N interferers; return manifest fields."""
    _require_fg_label(soundbank_root, SPEECH_LABEL)
    _require_fg_label(soundbank_root, INTERFERER_LABEL)

    duration = _audio_duration(bg_path, target_sr)
    if duration <= 0:
        raise ValueError(f"Background has zero duration: {bg_path}")

    fg_folder = soundbank_root / "foreground"
    bg_folder = soundbank_root / "background"
    sc = _configure_scaper(duration, fg_folder, bg_folder, target_sr, ref_db)
    _add_background(sc, bg_label, bg_path)
    _add_speech_event(sc, duration, snr)
    _add_interferer_events(
        sc,
        n_interferers=source_count.n_interferers,
        duration=duration,
        snr=snr,
        rng=rng,
    )

    out_mix_path.parent.mkdir(parents=True, exist_ok=True)
    out_jams_path.parent.mkdir(parents=True, exist_ok=True)

    audio, jam, _, _ = sc.generate(
        audio_path=str(out_mix_path),
        jams_path=str(out_jams_path),
        allow_repeated_label=True,
        allow_repeated_source=True,
        reverb=None,
        fix_clipping=False,
        peak_normalization=False,
        save_isolated_events=False,
        disable_sox_warnings=True,
    )

    if peak_norm and audio is not None:
        limited = peak_limit(audio)
        sf.write(out_mix_path, limited, target_sr)

    snr_mean, _ = _snr_from_jams(jam)
    speech_sources = _sources_by_label(jam, SPEECH_LABEL)
    interferer_sources = _sources_by_label(jam, INTERFERER_LABEL)
    speech_source = speech_sources[0] if speech_sources else ""
    n_events = 1 + source_count.n_interferers

    return {
        "mix_wav": str(out_mix_path.resolve()),
        "jams_path": str(out_jams_path.resolve()),
        "background_label": bg_label,
        "background_source": _soundbank_audio_path(bg_path),
        "speech_source": speech_source,
        "interferer_sources": json.dumps(interferer_sources),
        "foreground_source": speech_source,
        "source_count_tier": source_count.tier or "",
        "n_interferers": source_count.n_interferers,
        "n_events": n_events,
        "duration_sec": f"{duration:.6f}",
        "snr_tier": snr_tier or "",
        "snr_min_db": f"{snr.min_db:.4f}",
        "snr_max_db": f"{snr.max_db:.4f}",
        "snr_db_mean": f"{snr_mean:.4f}" if not np.isnan(snr_mean) else "",
        "peak_normalized": peak_norm,
    }


def generate_batch(
    *,
    soundbank_root: Path,
    out_dir: Path,
    source_count: SourceCountSpec,
    snr: SnrRange,
    rng: np.random.Generator,
    target_sr: int = 16000,
    max_mixes: int | None = None,
    peak_norm: bool = True,
    out_subdir: str | None = None,
    seed: int = 0,
    snr_tier: str | None = None,
) -> list[dict]:
    """Generate one mix per background file (shuffled), return manifest rows."""
    backgrounds = list_background_wavs(soundbank_root)
    if not backgrounds:
        raise FileNotFoundError(f"No background WAVs under {soundbank_root / 'background'}")

    bg_list = list(backgrounds)
    rng.shuffle(bg_list)
    n_mix = len(bg_list) if max_mixes is None else min(len(bg_list), max_mixes)

    if out_subdir is not None:
        sub = out_subdir
    elif source_count.tier:
        sub = f"sources_{source_count.tier}"
    else:
        sub = f"sources_n{source_count.n_interferers}"

    wav_dir = out_dir / sub
    jams_dir = wav_dir / "jams"
    wav_dir.mkdir(parents=True, exist_ok=True)
    jams_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for i in range(n_mix):
        bg_label, bg_path = bg_list[i]
        mix_path = wav_dir / f"mix_{i:06d}.wav"
        jams_path = jams_dir / f"mix_{i:06d}.jams"
        row = generate_soundscape(
            soundbank_root=soundbank_root,
            bg_label=bg_label,
            bg_path=bg_path,
            source_count=source_count,
            snr=snr,
            out_mix_path=mix_path,
            out_jams_path=jams_path,
            rng=rng,
            target_sr=target_sr,
            peak_norm=peak_norm,
            snr_tier=snr_tier,
        )
        row["seed"] = seed
        row["mix_index"] = i
        rows.append(row)
    return rows


def resolve_snr_for_source_count(
    snr_min: float | None,
    snr_max: float | None,
    snr_tier: str | None,
) -> tuple[SnrRange, str | None]:
    """Resolve SNR; default medium when sweeping source count."""
    if snr_min is not None and snr_max is not None:
        return SnrRange(float(snr_min), float(snr_max)), snr_tier
    if snr_tier is not None:
        return SnrRange.from_tier(snr_tier), snr_tier
    return SnrRange.from_tier("medium"), "medium"


__all__ = [
    "INTERFERER_LABEL",
    "MANIFEST_FIELDS",
    "SNR_TIERS",
    "SOURCE_COUNT_TIERS",
    "SPEECH_LABEL",
    "SourceCountSpec",
    "generate_batch",
    "generate_soundscape",
    "resolve_snr_for_source_count",
    "resolve_source_count",
]
