"""ERA5 dataset definitions and their shared raw-tensor contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    variables: tuple[str, ...]
    field_shape: tuple[int, int, int]
    train_years: tuple[str, ...]
    val_years: tuple[str, ...] | None
    train_ratio: float | None
    test_years: tuple[str, ...]


DATASET_SPECS = {
    "era5-high": DatasetSpec(
        name="era5-high",
        variables=("u", "q", "t", "z"),
        field_shape=(37, 721, 1440),
        train_years=("2021", "2022"),
        val_years=("2023",),
        train_ratio=None,
        test_years=("2024",),
    ),
    "era5-low": DatasetSpec(
        name="era5-low",
        variables=("u", "q", "t", "z"),
        field_shape=(9, 128, 256),
        train_years=("2023",),
        val_years=None,
        train_ratio=0.9,
        test_years=("2024",),
    ),
}
DATASET_NAMES = tuple(DATASET_SPECS)


def dataset_spec(name: str) -> DatasetSpec:
    try:
        return DATASET_SPECS[str(name)]
    except KeyError as exc:
        raise ValueError(
            f"unknown dataset {name!r}; expected one of {DATASET_NAMES}"
        ) from exc


def resolve_data_root(name: str, override: str | Path | None) -> str:
    dataset_spec(name)
    if override is None:
        raise ValueError("--data-root is required")
    return str(Path(override).expanduser().resolve())


def validate_dataset_variable(
    name: str,
    var_name: str,
    field_shape: tuple[int, ...] | None = None,
) -> None:
    spec = dataset_spec(name)
    if var_name not in spec.variables:
        raise ValueError(
            f"dataset {name!r} does not contain variable {var_name!r}; "
            f"expected one of {spec.variables}"
        )
    if field_shape is not None and tuple(field_shape) != spec.field_shape:
        raise ValueError(
            f"dataset {name!r} variable {var_name!r} has field shape "
            f"{tuple(field_shape)}, expected {spec.field_shape}"
        )


__all__ = [
    "DATASET_NAMES",
    "DATASET_SPECS",
    "DatasetSpec",
    "dataset_spec",
    "resolve_data_root",
    "validate_dataset_variable",
]
