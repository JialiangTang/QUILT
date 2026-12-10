"""Portable path resolution for JSON experiment configuration."""

from __future__ import annotations

from pathlib import Path


def resolve_config_path(value: str, *, base_dir: str | Path) -> str:
    """Resolve one path relative to the configuration file that declares it."""

    candidate = Path(str(value)).expanduser()
    if not candidate.is_absolute():
        candidate = Path(base_dir) / candidate
    return str(candidate.resolve())
