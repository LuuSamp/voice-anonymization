"""Path resolution for stale manifest CSV entries."""

from __future__ import annotations

from pathlib import Path

_PATH_REMAPS: tuple[tuple[str, str], ...] = (
    ("data/mixes_train/", "data/synthetic/mixes_train/"),
    ("data/mixes_eval/", "data/synthetic/mixes_eval/"),
    ("data/unet/voice_stems/", "data/processed/unet/voice_stems/"),
)


def find_repo_root(start: Path | None = None) -> Path:
    """Best-effort repository root for resolving stale manifest paths."""
    candidates = [start] if start else []
    candidates.append(Path.cwd())
    candidates.extend(Path.cwd().parents)
    seen: set[Path] = set()
    for base in candidates:
        if base is None:
            continue
        base = base.resolve()
        if base in seen:
            continue
        seen.add(base)
        if (base / "src" / "evaluation").is_dir() and (base / "requirements.txt").is_file():
            return base
    return Path.cwd().resolve()


def resolve_manifest_path(path: str | Path, repo_root: Path | None = None) -> Path:
    """Resolve a manifest audio path, including legacy CSV layouts."""
    p = Path(path)
    if p.is_file():
        return p.resolve()

    repo = repo_root or find_repo_root()
    candidates: list[Path] = []
    text = str(p)

    for old, new in _PATH_REMAPS:
        if old in text:
            remapped = text.replace(old, new, 1)
            candidates.append(Path(remapped))
            if not Path(remapped).is_absolute():
                candidates.append(repo / remapped)

    if p.is_absolute():
        try:
            candidates.append(repo / p.relative_to(repo))
        except ValueError:
            candidates.append(repo / p.name)
    else:
        candidates.append(repo / p)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    data_root = repo / "data"
    if data_root.is_dir():
        matches = sorted(data_root.rglob(p.name))
        if matches:
            for preferred in ("synthetic", "processed"):
                for match in matches:
                    if preferred in match.parts:
                        return match.resolve()
            return matches[0].resolve()

    return p


def normalize_row_paths(row: dict[str, str], repo_root: Path | None = None) -> dict[str, str]:
    """Return a copy of ``row`` with resolved ``mix_wav`` / ``voice_wav`` paths."""
    out = dict(row)
    repo = repo_root or find_repo_root()
    for key in ("mix_wav", "voice_wav"):
        if out.get(key):
            out[key] = str(resolve_manifest_path(out[key], repo_root=repo))
    return out


def row_paths_exist(row: dict[str, str], repo_root: Path | None = None) -> bool:
    """True when both mix and voice WAV paths resolve to existing files."""
    normalized = normalize_row_paths(row, repo_root=repo_root)
    return Path(normalized["mix_wav"]).is_file() and Path(normalized["voice_wav"]).is_file()
