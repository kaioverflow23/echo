"""Climate tensor data configuration."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any, Iterable, Mapping, Optional


@dataclass(frozen=True)
class ClimateDataConfig:
    """Configuration for timestamp-level raw climate tensors."""

    data_root: str
    dataset_name: str
    var_name: str = "u"
    batch_size: int = 2
    num_workers: int = 0
    split_seed: Optional[int] = 42
    train_years: Optional[Iterable[str] | str] = None
    val_years: Optional[Iterable[str] | str] = None
    train_ratio: Optional[float] = None
    test_years: Optional[Iterable[str] | str] = None
    split_ratios: Optional[tuple[float, float, float]] = None

    def __post_init__(self) -> None:
        if self.split_ratios is None:
            return
        ratios = self.split_ratios
        if (
            len(ratios) != 3
            or any(not math.isfinite(value) or value <= 0 for value in ratios)
            or not math.isfinite(sum(ratios))
        ):
            raise ValueError("split_ratios must contain three finite positive weights")
        if any(value is not None for value in (
            self.train_years, self.val_years, self.test_years, self.train_ratio,
        )):
            raise ValueError("split_ratios cannot be combined with years or train_ratio")
        if self.split_seed is None:
            raise ValueError("split_ratios requires a fixed split_seed")


def climate_data_config(
    values: Mapping[str, Any],
    **overrides: Any,
) -> ClimateDataConfig:
    """Load current data settings while ignoring obsolete manifest fields."""

    allowed = {field.name for field in fields(ClimateDataConfig)}
    normalized = {key: value for key, value in values.items() if key in allowed}
    normalized.update(overrides)
    return ClimateDataConfig(**normalized)


__all__ = ["ClimateDataConfig", "climate_data_config"]
