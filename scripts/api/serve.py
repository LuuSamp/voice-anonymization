#!/usr/bin/env python3
"""Serve the voice-anonymization FastAPI app."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common import REPO_ROOT, ensure_repo_on_path

ensure_repo_on_path()

from src.source_separation.registry import DEFAULT_MODELS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models-config",
        type=Path,
        default=Path(os.environ.get("ANON_MODELS_CONFIG", DEFAULT_MODELS)),
        help="Path to models.yaml registry",
    )
    p.add_argument(
        "--default-model",
        type=str,
        default=os.environ.get("ANON_DEFAULT_MODEL") or None,
        help="Default model id from the registry (overrides models.yaml default)",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional one-off checkpoint injected as registry id 'legacy'",
    )
    p.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models_config = Path(args.models_config).expanduser()
    if not models_config.is_absolute():
        models_config = (REPO_ROOT / models_config).resolve()
    os.environ["ANON_MODELS_CONFIG"] = str(models_config)
    os.environ["ANON_DEVICE"] = args.device
    if args.default_model:
        os.environ["ANON_DEFAULT_MODEL"] = args.default_model

    legacy_ckpt = None
    if args.checkpoint is not None:
        ckpt = Path(args.checkpoint).expanduser()
        if not ckpt.is_absolute():
            ckpt = (REPO_ROOT / ckpt).resolve()
        legacy_ckpt = ckpt
        os.environ["ANON_CHECKPOINT"] = str(ckpt)

    import uvicorn

    from src.api.app import create_app

    app = create_app(
        checkpoint=legacy_ckpt,
        device=args.device,
        models_config=models_config,
        default_model=args.default_model,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
