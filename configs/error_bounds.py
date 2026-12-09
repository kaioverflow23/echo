"""Canonical error-bound convention for ECHO climate variables."""

from __future__ import annotations

import math


UNIFIED_ALPHA = 0.1

# Physical absolute-error scales at alpha = 1.0.  ECHO experiments use the
# fixed UNIFIED_ALPHA below and pass only the resulting absolute bound into the
# runtime codec.
BASE_ERROR_BOUND_BY_VARIABLE = {
    "t": 0.1,
    "z": 100.0,
    "u": 0.5,
    "q": 1.0e-2,
}

# Canonical runtime values are written explicitly so manifests and codec
# metadata contain the familiar decimal bounds rather than multiplication
# artifacts such as 0.010000000000000002.
ERROR_BOUND_BY_VARIABLE = {
    "t": 0.01,
    "z": 10.0,
    "u": 0.05,
    "q": 1.0e-3,
}


def resolve_error_bound(var_name: str, override: float | None = None) -> float:
    """Return an explicit override or the canonical bound for ``var_name``."""

    if override is None:
        try:
            return ERROR_BOUND_BY_VARIABLE[var_name]
        except KeyError as exc:
            supported = ", ".join(sorted(ERROR_BOUND_BY_VARIABLE))
            raise ValueError(
                f"no default error bound for var-name={var_name!r}; "
                f"supported variables: {supported}, or pass --error-bound"
            ) from exc

    value = float(override)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("error-bound must be finite and positive")
    return value


__all__ = [
    "BASE_ERROR_BOUND_BY_VARIABLE",
    "ERROR_BOUND_BY_VARIABLE",
    "UNIFIED_ALPHA",
    "resolve_error_bound",
]
