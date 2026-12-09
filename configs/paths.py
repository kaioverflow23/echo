"""Portable default location for generated ECHO artifacts."""

from __future__ import annotations

import os
from pathlib import Path


DEFAULT_EXPERIMENT_ROOT = Path(
    os.environ.get(
        "ECHO_EXP_ROOT",
        str(Path(__file__).resolve().parents[1] / "artifacts"),
    )
).expanduser()


__all__ = ["DEFAULT_EXPERIMENT_ROOT"]
