"""Verified vertical-coordinate discovery for raw climate fields."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

STANDARD_PRESSURE_LEVELS_HPA: tuple[float, ...] = (
    1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225,
    250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 775, 800,
    825, 850, 875, 900, 925, 950, 975, 1000,
)


@dataclass(frozen=True)
class PressureLevelMetadata:
    """Pressure coordinates and the artifact from which they were read."""

    values_hpa: tuple[float, ...]
    source: str


def _validated_hpa_values(
    values: Sequence[float],
    *,
    expected_levels: int,
    source: str,
) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if len(result) != expected_levels:
        raise ValueError(
            f"pressure coordinate from {source} contains {len(result)} levels; "
            f"the raw tensor metadata requires {expected_levels}"
        )
    if any(not math.isfinite(value) or value <= 0 for value in result):
        raise ValueError(f"pressure coordinate from {source} must be finite and positive")
    if len(set(result)) != len(result):
        raise ValueError(f"pressure coordinate from {source} contains duplicate levels")
    return result


def _metadata_level_count(metadata: Mapping[str, Any], var_name: str) -> int | None:
    variables = metadata.get("variables")
    if not isinstance(variables, Mapping) or var_name not in variables:
        raise KeyError(f"variable {var_name!r} is absent from raw metadata")
    variable = variables[var_name]
    tensor_dims = list(variable["tensor_dims"])
    level_dims = [
        str(name)
        for name in tensor_dims
        if str(name) == "level" or str(name).endswith("_level")
    ]
    if not level_dims:
        return None
    if len(level_dims) != 1:
        raise ValueError(
            f"variable {var_name!r} has ambiguous vertical dimensions: {level_dims}"
        )
    source_dims = list(variable["source_dims"])
    source_shape = list(variable["source_shape"])
    return int(source_shape[source_dims.index(level_dims[0])])


def _coordinate_values_hpa(coordinate: Any, *, source: str) -> tuple[float, ...]:
    values = tuple(float(value) for value in coordinate[:].tolist())
    units = str(getattr(coordinate, "units", "")).strip().lower()
    if units in {"pa", "pascal", "pascals"}:
        return tuple(value / 100.0 for value in values)
    if units in {"hpa", "hectopascal", "hectopascals", "mbar", "millibar"}:
        return values
    if units:
        raise ValueError(f"unsupported pressure unit {units!r} in {source}")

    # The current ERA5 files omit the unit attribute.  Accept unitless values
    # only when every value is one of the repository's recorded standard hPa
    # pressure levels; otherwise their physical unit is ambiguous.
    standard = set(float(value) for value in STANDARD_PRESSURE_LEVELS_HPA)
    if all(value in standard for value in values):
        return values
    raise ValueError(
        f"level coordinate in {source} has no units and is not a recognized "
        "ERA5 pressure-level sequence"
    )


def discover_pressure_levels_hpa(
    data_root: str | Path,
    var_name: str,
) -> PressureLevelMetadata | None:
    """Discover a pressure axis without changing the tensor sample interface.

    Inline ``pressure_levels_hpa`` metadata is preferred.  Otherwise the
    function follows the raw dataset's recorded ``source`` directory and reads
    the coordinate from the NetCDF variable matching ``var_name``.  NetCDF data
    arrays are never loaded; only headers and the short coordinate vector are
    read.
    """

    root = Path(data_root).expanduser().resolve()
    metadata_path = root / "metadata.json"
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    expected_levels = _metadata_level_count(metadata, str(var_name))
    if expected_levels is None:
        return None

    variable_metadata = metadata["variables"][str(var_name)]
    inline = variable_metadata.get("pressure_levels_hpa")
    if inline is None:
        inline = metadata.get("pressure_levels_hpa")
    if inline is not None:
        values = _validated_hpa_values(
            inline,
            expected_levels=expected_levels,
            source=str(metadata_path),
        )
        return PressureLevelMetadata(values, str(metadata_path))

    source_root_value = metadata.get("source")
    if not source_root_value:
        return None
    source_root = Path(str(source_root_value)).expanduser()
    if not source_root.is_absolute():
        source_root = root / source_root
    if not source_root.is_dir():
        return None

    try:
        from netCDF4 import Dataset
    except ImportError as error:  # pragma: no cover - environment-specific fallback
        raise RuntimeError(
            "netCDF4 is required to discover pressure levels from source files; "
            "supply --pressure-levels-hpa explicitly"
        ) from error

    matches: list[PressureLevelMetadata] = []
    for source_path in sorted(source_root.rglob("*.nc")):
        with Dataset(source_path, mode="r") as dataset:
            data_variable = dataset.variables.get(str(var_name))
            if data_variable is None:
                continue
            level_dims = [
                str(name)
                for name in data_variable.dimensions
                if str(name) == "level" or str(name).endswith("_level")
            ]
            if not level_dims:
                continue
            if len(level_dims) != 1:
                raise ValueError(
                    f"{source_path} has ambiguous vertical dimensions: {level_dims}"
                )
            coordinate = dataset.variables.get(level_dims[0])
            if coordinate is None:
                raise ValueError(
                    f"{source_path} has a {level_dims[0]!r} dimension but no coordinate"
                )
            values = _coordinate_values_hpa(coordinate, source=str(source_path))
            values = _validated_hpa_values(
                values,
                expected_levels=expected_levels,
                source=str(source_path),
            )
            matches.append(PressureLevelMetadata(values, str(source_path)))

    if not matches:
        return None
    reference = matches[0]
    for match in matches[1:]:
        if match.values_hpa != reference.values_hpa:
            raise ValueError(
                "multiple source NetCDF files expose inconsistent pressure coordinates "
                f"for variable {var_name!r}"
            )
    return reference


def pressure_level_metadata_from_values(
    data_root: str | Path,
    var_name: str,
    values_hpa: Sequence[float],
    *,
    source: str,
) -> PressureLevelMetadata:
    """Validate explicitly supplied pressures against the selected raw data."""

    root = Path(data_root).expanduser().resolve()
    metadata_path = root / "metadata.json"
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    expected_levels = _metadata_level_count(metadata, str(var_name))
    if expected_levels is None:
        raise ValueError(
            f"variable {var_name!r} has no level axis but pressure levels were supplied"
        )
    values = _validated_hpa_values(
        values_hpa,
        expected_levels=expected_levels,
        source=source,
    )
    return PressureLevelMetadata(values, source)


__all__ = [
    "PressureLevelMetadata",
    "discover_pressure_levels_hpa",
    "pressure_level_metadata_from_values",
]
