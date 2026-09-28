"""FastAPI app for on-demand separate / blur / full-pipeline processing."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.pipeline import anonymize_audio, blur_audio
from src.source_separation import load_unet_checkpoint, separate_voice
from src.source_separation.audioset_preprocess import spec_png_bytes
from src.source_separation.registry import DEFAULT_MODELS, load_models_registry

BLUR_MODES = ("cascade", "low_pass", "mfcc")
MAX_SECONDS = 60.0
DEFAULT_CHECKPOINT = Path("checkpoints/unet_run1/unet_voice_sep.pt")


def _wav_b64(y: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(y, dtype=np.float32), int(sr), format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _spec_b64(y: np.ndarray, sr: int) -> str:
    return base64.b64encode(spec_png_bytes(np.asarray(y, dtype=np.float32), int(sr))).decode("ascii")


def _parse_include_specs(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _stem_payload(
    stems: dict[str, tuple[np.ndarray, int]],
    *,
    include_specs: bool,
) -> dict[str, Any]:
    wavs = {key: _wav_b64(y, sr) for key, (y, sr) in stems.items()}
    payload: dict[str, Any] = {"wavs": wavs}
    if include_specs:
        payload["specs"] = {key: _spec_b64(y, sr) for key, (y, sr) in stems.items()}
    return payload


def create_app(
    checkpoint: str | Path | None = None,
    device: str = "auto",
    *,
    models_config: str | Path | None = None,
    default_model: str | None = None,
) -> FastAPI:
    device_name = os.environ.get("ANON_DEVICE", device)
    registry = load_models_registry(models_config or os.environ.get("ANON_MODELS_CONFIG") or DEFAULT_MODELS)
    models: dict[str, dict[str, Any]] = dict(registry["models"])

    # Legacy single-checkpoint inject (serve.py --checkpoint / ANON_CHECKPOINT).
    legacy_ckpt = checkpoint or os.environ.get("ANON_CHECKPOINT")
    if legacy_ckpt:
        ckpt_path = Path(legacy_ckpt).expanduser()
        if not ckpt_path.is_absolute():
            ckpt_path = (Path.cwd() / ckpt_path).resolve()
        legacy_id = "legacy"
        models[legacy_id] = {
            "id": legacy_id,
            "label": f"Legacy ({ckpt_path.name})",
            "train_set": "",
            "checkpoint": ckpt_path,
            "available": ckpt_path.is_file(),
        }

    env_default = (default_model or os.environ.get("ANON_DEFAULT_MODEL") or "").strip() or None
    default_id = env_default or registry.get("default")
    if default_id not in models:
        default_id = next(iter(models), None)
    # Prefer an available model when the configured default is missing on disk.
    if default_id and not models[default_id]["available"]:
        available = [mid for mid, meta in models.items() if meta["available"]]
        if available:
            preferred = [mid for mid in available if mid != "legacy"]
            default_id = preferred[0] if preferred else available[0]

    state: dict[str, Any] = {
        "models": {},  # id -> (net, config, device)
        "registry": models,
        "default": default_id,
    }

    app = FastAPI(title="Voice anonymization API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _refresh_availability() -> None:
        for meta in state["registry"].values():
            meta["available"] = Path(meta["checkpoint"]).is_file()

    def _models_payload() -> dict[str, Any]:
        _refresh_availability()
        return {
            "models": [
                {
                    "id": meta["id"],
                    "label": meta["label"],
                    "train_set": meta["train_set"],
                    "checkpoint": str(meta["checkpoint"]),
                    "available": bool(meta["available"]),
                }
                for meta in state["registry"].values()
            ],
            "default": state["default"],
        }

    def _resolve_model_id(model: str | None) -> str:
        _refresh_availability()
        requested = (model or "").strip() or state["default"]
        if not requested:
            raise HTTPException(status_code=503, detail="No models configured")
        meta = state["registry"].get(requested)
        if meta is None:
            known = ", ".join(sorted(state["registry"])) or "(none)"
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model {requested!r}; available ids: {known}",
            )
        if not meta["available"]:
            available = [mid for mid, m in state["registry"].items() if m["available"]]
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model {requested!r} checkpoint missing: {meta['checkpoint']}. "
                    f"Available: {', '.join(available) or '(none)'}"
                ),
            )
        return requested

    def _load_model(model_id: str) -> tuple:
        if model_id in state["models"]:
            return state["models"][model_id]
        meta = state["registry"][model_id]
        ckpt = Path(meta["checkpoint"])
        if not ckpt.is_file():
            raise HTTPException(status_code=503, detail=f"U-Net checkpoint not found: {ckpt}")
        net, config, dev = load_unet_checkpoint(ckpt, device=device_name)
        state["models"][model_id] = (net, config, dev)
        return net, config, dev

    async def _read_audio(audio: UploadFile) -> tuple[np.ndarray, int]:
        raw = await audio.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        try:
            y, sr = librosa.load(io.BytesIO(raw), sr=None, mono=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc
        y = np.asarray(y, dtype=np.float32)
        if y.size == 0:
            raise HTTPException(status_code=400, detail="Decoded audio is empty")
        duration = float(len(y) / sr) if sr else 0.0
        if duration > MAX_SECONDS:
            raise HTTPException(
                status_code=400,
                detail=f"Audio is {duration:.1f}s; max allowed is {MAX_SECONDS:.0f}s",
            )
        return y, int(sr)

    def _parse_blur_mode(blur_mode: str) -> str:
        mode = (blur_mode or "cascade").strip().lower()
        if mode not in BLUR_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"blur_mode must be one of: {', '.join(BLUR_MODES)}",
            )
        return mode

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/models")
    def list_models() -> dict[str, Any]:
        return _models_payload()

    @app.post("/separate")
    async def separate(
        audio: UploadFile = File(...),
        blur_mode: str = Form("cascade"),
        include_specs: bool = Form(False),
        model: str = Form(""),
    ) -> dict[str, Any]:
        y, sr = await _read_audio(audio)
        mode = _parse_blur_mode(blur_mode)
        want_specs = _parse_include_specs(include_specs)
        model_id = _resolve_model_id(model)
        net, config, dev = _load_model(model_id)
        voice_est, background_est, sr_out = separate_voice(y, sr, net, config, dev)
        if sr_out != sr:
            mix = librosa.resample(y, orig_sr=sr, target_sr=sr_out).astype(np.float32)
        else:
            mix = y
        payload = _stem_payload(
            {
                "mix": (mix, sr_out),
                "voice_est": (voice_est, sr_out),
                "background_est": (background_est, sr_out),
            },
            include_specs=want_specs,
        )
        return {"sr": sr_out, "blur_mode": mode, "model": model_id, **payload}

    @app.post("/blur")
    async def blur(
        audio: UploadFile = File(...),
        blur_mode: str = Form("cascade"),
        include_specs: bool = Form(False),
    ) -> dict[str, Any]:
        y, sr = await _read_audio(audio)
        mode = _parse_blur_mode(blur_mode)
        want_specs = _parse_include_specs(include_specs)
        blurred, sr_out = blur_audio(y, sr, blur_mode=mode)
        if sr_out != sr:
            blurred = librosa.resample(
                np.asarray(blurred, dtype=np.float32),
                orig_sr=sr_out,
                target_sr=sr,
            ).astype(np.float32)
            sr_out = sr
        payload = _stem_payload(
            {
                "mix": (y, sr_out),
                "blurred_voice": (blurred, sr_out),
            },
            include_specs=want_specs,
        )
        return {"sr": sr_out, "blur_mode": mode, **payload}

    @app.post("/run_pipeline")
    async def run_pipeline(
        audio: UploadFile = File(...),
        blur_mode: str = Form("cascade"),
        include_specs: bool = Form(False),
        model: str = Form(""),
    ) -> dict[str, Any]:
        y, sr = await _read_audio(audio)
        mode = _parse_blur_mode(blur_mode)
        want_specs = _parse_include_specs(include_specs)
        model_id = _resolve_model_id(model)
        net, config, dev = _load_model(model_id)
        result = anonymize_audio(
            y,
            sr,
            model=net,
            config=config,
            device=dev,
            blur_mode=mode,
        )
        if result.sr != sr:
            mix = librosa.resample(y, orig_sr=sr, target_sr=result.sr).astype(np.float32)
        else:
            mix = y
        payload = _stem_payload(
            {
                "mix": (mix, result.sr),
                "voice_est": (result.voice_est, result.sr),
                "background_est": (result.background_est, result.sr),
                "blurred_voice": (result.blurred_voice, result.sr),
                "anonymized_mix": (result.anonymized_mix, result.sr),
            },
            include_specs=want_specs,
        )
        return {"sr": result.sr, "blur_mode": result.blur_mode, "model": model_id, **payload}

    return app


app = create_app()
