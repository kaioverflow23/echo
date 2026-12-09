"""Timestamp-level climate data access for ECHO."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

try:
    import lightning.pytorch as pl
except ModuleNotFoundError:
    import pytorch_lightning as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.memory_guard import start_memory_guard
from utils.cpu_memory import check_cpu_allocation
from configs.data import ClimateDataConfig
from configs.datasets import validate_dataset_variable


FP_RE = re.compile(r"^(\d{10})\.fp(32|64)$")


def normalize_years(years: Iterable[str] | str | None) -> list[str] | None:
    if years is None:
        return None
    return [str(years)] if isinstance(years, str) else [str(value) for value in years]


def read_metadata(root: Path) -> dict:
    path = root / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"metadata.json not found under {root}")
    return json.loads(path.read_text(encoding="utf-8"))


def dtype_from_metadata(meta: dict, var_name: str) -> np.dtype:
    name = str(
        meta["variables"][var_name].get("output_dtype")
        or meta.get("dtype")
        or "fp32"
    )
    if name == "fp32":
        return np.dtype("<f4")
    if name == "fp64":
        return np.dtype("<f8")
    raise ValueError(f"unsupported fp dtype for {var_name}: {name}")


def tensor_shape_from_metadata(meta: dict, var_name: str) -> tuple[int, ...]:
    variable = meta["variables"][var_name]
    for key in ("tensor_shape", "shape"):
        raw_shape = variable.get(key, meta.get(key))
        if raw_shape is not None:
            result = tuple(int(size) for size in raw_shape)
            if len(result) == 4:
                result = result[1:]
            if len(result) not in (2, 3):
                raise ValueError(
                    f"{key} for {var_name!r} must describe a 2D or 3D field"
                )
            return result
    dimensions = list(variable["source_dims"])
    shape = list(variable["source_shape"])
    time_axis = dimensions.index(str(variable["time_dim"]))
    result = tuple(int(size) for index, size in enumerate(shape) if index != time_axis)
    if len(result) not in (2, 3):
        raise ValueError("each timestamp must be a 2D or 3D field")
    return result


def timestamp_key(path: Path) -> str:
    match = FP_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected fp filename: {path}")
    return match.group(1)


def discover_fp_files(root: Path, var_name: str, dtype: np.dtype) -> list[Path]:
    suffix = "fp32" if dtype == np.dtype("<f4") else "fp64"
    variable_root = root / var_name
    if not variable_root.is_dir():
        raise FileNotFoundError(
            f"variable directory not found: {variable_root}; expected "
            "ROOT/VARIABLE/YYYY/MM/YYYYMMDDHH.fp32"
        )
    files = sorted(variable_root.glob(f"*/*/*.{suffix}"), key=timestamp_key)
    if not files:
        raise FileNotFoundError(f"no .{suffix} files found under {variable_root}")
    keys = [timestamp_key(path) for path in files]
    if len(keys) != len(set(keys)):
        raise ValueError(
            f"duplicate timestamp filenames found for {var_name!r} under "
            f"{variable_root}"
        )
    return files


class ClimateTensorDataset(Dataset):
    """Read one complete 2D/3D field per timestamp without changing its source."""

    def __init__(
        self,
        data_root: str,
        dataset_name: str,
        var_name: str = "u",
        years: Iterable[str] | str | None = None,
    ) -> None:
        if not data_root:
            raise ValueError("data_root must be provided")
        self.data_root = Path(data_root).expanduser().resolve()
        self.dataset_name = dataset_name
        self.var_name = str(var_name)
        self.years = normalize_years(years)
        self.metadata = read_metadata(self.data_root)
        if self.var_name not in self.metadata["variables"]:
            raise KeyError(f"variable {self.var_name!r} is absent from metadata")
        self.dtype = dtype_from_metadata(self.metadata, self.var_name)
        self.shape = tensor_shape_from_metadata(self.metadata, self.var_name)
        validate_dataset_variable(self.dataset_name, self.var_name, self.shape)
        files = discover_fp_files(self.data_root, self.var_name, self.dtype)
        if self.years is not None:
            requested = set(self.years)
            files = [path for path in files if timestamp_key(path)[:4] in requested]
            present = {timestamp_key(path)[:4] for path in files}
            missing = sorted(requested - present)
            if missing:
                raise FileNotFoundError(f"no fp files found for years={missing}")
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.files[int(index)]
        expected = int(np.prod(self.shape, dtype=np.int64))
        expected_bytes = expected * self.dtype.itemsize
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"file size mismatch for {path}: "
                f"{actual_bytes} bytes != {expected_bytes} bytes"
            )
        values = np.fromfile(path, dtype=self.dtype)
        if values.size != expected:
            raise ValueError(f"file size mismatch for {path}: {values.size} != {expected}")
        tensor = torch.as_tensor(values.reshape(self.shape), dtype=torch.float32)
        return tensor.unsqueeze(0) if tensor.ndim == 2 else tensor


class ClimateCausalDataModule(pl.LightningDataModule):
    """Deterministically split and batch independent timestamp fields."""

    def __init__(self, config: ClimateDataConfig, **overrides: object) -> None:
        super().__init__()
        values = dict(config.__dict__)
        values.update(overrides)
        self.config = ClimateDataConfig(**values)
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None
        self.predict_dataset: Optional[Dataset] = None

    def _dataset(
        self,
        years: Iterable[str] | str | None,
    ) -> ClimateTensorDataset:
        return ClimateTensorDataset(
            data_root=self.config.data_root,
            dataset_name=self.config.dataset_name,
            var_name=self.config.var_name,
            years=years,
        )

    def _test_years(self) -> Iterable[str] | str | None:
        if self.config.test_years is None:
            raise ValueError("test_years must be configured")
        return self.config.test_years

    def setup(self, stage: Optional[str] = None) -> None:
        start_memory_guard()
        if self.config.split_ratios is not None:
            if self.train_dataset is None:
                full = self._dataset(None)
                ratios = self.config.split_ratios
                total = sum(ratios)
                training = int(len(full) * (ratios[0] / total))
                validation = int(len(full) * (ratios[1] / total))
                testing = len(full) - training - validation
                if min(training, validation, testing) <= 0:
                    raise ValueError("split_ratios must produce three non-empty splits")
                generator = torch.Generator().manual_seed(int(self.config.split_seed))
                self.train_dataset, self.val_dataset, self.test_dataset = (
                    torch.utils.data.random_split(
                        full, [training, validation, testing], generator=generator,
                    )
                )
            self.predict_dataset = self.test_dataset
            return
        if stage is None or stage in ("fit", "validate"):
            train_years = self.config.train_years
            val_years = self.config.val_years
            train_ratio = self.config.train_ratio
            if train_years is None:
                raise ValueError("train_years must be configured")
            if train_ratio is not None:
                ratio = float(train_ratio)
                if not 0.0 < ratio < 1.0:
                    raise ValueError("train_ratio must be in (0, 1)")
                if val_years is not None:
                    raise ValueError(
                        "val_years must be omitted when train_ratio is configured"
                    )
                full = self._dataset(train_years)
                training = int(ratio * len(full))
                validation = len(full) - training
                if training <= 0 or validation <= 0:
                    raise ValueError(
                        "train_ratio must produce non-empty train and validation sets"
                    )
                generator = (
                    None
                    if self.config.split_seed is None
                    else torch.Generator().manual_seed(int(self.config.split_seed))
                )
                self.train_dataset, self.val_dataset = torch.utils.data.random_split(
                    full, [training, validation], generator=generator
                )
            else:
                if val_years is None:
                    raise ValueError(
                        "val_years must be configured when train_ratio is omitted"
                    )
                self.train_dataset = self._dataset(train_years)
                self.val_dataset = self._dataset(val_years)
                train_files = {
                    timestamp_key(path)
                    for path in self.train_dataset.files
                }
                val_files = {
                    timestamp_key(path)
                    for path in self.val_dataset.files
                }
                overlap = sorted(train_files.intersection(val_files))
                if overlap:
                    raise ValueError(
                        "explicit train/validation years overlap at timestamp "
                        f"{overlap[0]}"
                    )
        if stage is None or stage == "test":
            self.test_dataset = self._dataset(self._test_years())
        if stage is None or stage == "predict":
            self.predict_dataset = self._dataset(self._test_years())

    def _loader(self, dataset: Optional[Dataset], shuffle: bool) -> DataLoader:
        if dataset is None:
            raise RuntimeError("setup() must be called before requesting a dataloader")
        base = dataset
        while isinstance(base, torch.utils.data.Subset):
            base = base.dataset
        if isinstance(base, ClimateTensorDataset):
            check_cpu_allocation(min(self.config.batch_size, len(dataset)) * math.prod(base.shape)
                                 * 4 * (1 + self.config.num_workers))
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.num_workers,
            pin_memory=False,
            **({"prefetch_factor": 1} if self.config.num_workers else {}),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, False)

    def predict_dataloader(self) -> DataLoader:
        return self._loader(self.predict_dataset, False)


__all__ = ["ClimateCausalDataModule", "ClimateTensorDataset"]
