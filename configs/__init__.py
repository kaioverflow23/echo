"""Configuration dataclasses for ECHO experiments."""

from configs.data import ClimateDataConfig
from configs.datasets import (
    DATASET_NAMES,
    DATASET_SPECS,
    DatasetSpec,
    dataset_spec,
    resolve_data_root,
    validate_dataset_variable,
)
from configs.error_bounds import (
    BASE_ERROR_BOUND_BY_VARIABLE,
    ERROR_BOUND_BY_VARIABLE,
    UNIFIED_ALPHA,
    resolve_error_bound,
)
from configs.model import ECHOModelConfig
from configs.paths import DEFAULT_EXPERIMENT_ROOT

__all__ = [
    "BASE_ERROR_BOUND_BY_VARIABLE",
    "ClimateDataConfig",
    "DATASET_NAMES",
    "DATASET_SPECS",
    "DatasetSpec",
    "ECHOModelConfig",
    "DEFAULT_EXPERIMENT_ROOT",
    "ERROR_BOUND_BY_VARIABLE",
    "UNIFIED_ALPHA",
    "dataset_spec",
    "resolve_error_bound",
    "resolve_data_root",
    "validate_dataset_variable",
]
