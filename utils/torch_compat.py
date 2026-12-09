"""Compatibility helpers for PyTorch 1.13 through current releases."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import torch


def load_checkpoint(path: str | Path, *, map_location: str = "cpu") -> Any:
    kwargs: dict[str, Any] = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def set_highest_float32_matmul_precision() -> None:
    setter = getattr(torch, "set_float32_matmul_precision", None)
    if setter is not None:
        setter("highest")
