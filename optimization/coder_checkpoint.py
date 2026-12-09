"""True C++ coder checkpoint selection during Lightning training."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

try:
    import lightning.pytorch as pl
except ModuleNotFoundError:
    import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from coder import compress_structured_bitstreams
from models.runtime.codec import encode_fields


class LatestStateCheckpoint(pl.Callback):
    """Persist the actual latest epoch independently of proxy improvement."""

    def __init__(self, checkpoint_path: Path) -> None:
        super().__init__()
        self.checkpoint_path = Path(checkpoint_path)

    @property
    def state_key(self) -> str:
        return "LatestStateCheckpoint"

    def on_validation_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        del pl_module
        if trainer.sanity_checking:
            return
        self._save(trainer)

    def on_fit_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        del pl_module
        self._save(trainer)

    def _save(self, trainer: pl.Trainer) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.checkpoint_path.with_suffix(".ckpt.tmp")
        trainer.save_checkpoint(str(temporary))
        temporary.replace(self.checkpoint_path)


class CompressedBytesCheckpoint(pl.Callback):
    """Select a checkpoint by exact bytes on one fixed validation subset."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        checkpoint_dir: Path,
        metrics_path: Path,
        every_n_epochs: int,
        batch_size: int,
        num_workers: int,
        error_bound: float,
        radius: int | None,
        vertical_coords: Sequence[float] | torch.Tensor | None,
        zstd_level: int = 3,
        coder_workers: int | None = None,
    ) -> None:
        super().__init__()
        if len(dataset) <= 0:
            raise ValueError("coder selection dataset must not be empty")
        if every_n_epochs <= 0 or batch_size <= 0 or num_workers < 0:
            raise ValueError("invalid coder checkpoint loader configuration")
        self.dataset = dataset
        self.checkpoint_dir = Path(checkpoint_dir)
        self.metrics_path = Path(metrics_path)
        self.every_n_epochs = int(every_n_epochs)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.error_bound = float(error_bound)
        self.radius = radius
        self.vertical_coords = (
            None
            if vertical_coords is None
            else torch.as_tensor(vertical_coords, dtype=torch.float64, device="cpu")
        )
        self.zstd_level = int(zstd_level)
        self.coder_workers = coder_workers
        self.best_compressed_bytes: int | None = None
        self.best_epoch: int | None = None
        self.best_checkpoint_path = self.checkpoint_dir / "best_compressed_bytes.ckpt"

    @property
    def state_key(self) -> str:
        return "CompressedBytesCheckpoint"

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_compressed_bytes": self.best_compressed_bytes,
            "best_epoch": self.best_epoch,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        value = state_dict.get("best_compressed_bytes")
        epoch = state_dict.get("best_epoch")
        self.best_compressed_bytes = None if value is None else int(value)
        self.best_epoch = None if epoch is None else int(epoch)

    def _should_run(self, trainer: pl.Trainer) -> bool:
        epoch = int(trainer.current_epoch) + 1
        return epoch % self.every_n_epochs == 0 or epoch == int(trainer.max_epochs)

    @torch.no_grad()
    def _compressed_bytes(
        self,
        module: pl.LightningModule,
    ) -> tuple[int, int, int]:
        predictor = getattr(module, "predictor", None)
        if not isinstance(predictor, torch.nn.Module):
            raise TypeError("training module has no predictor")
        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False,
            **({"prefetch_factor": 1} if self.num_workers else {}),
        )
        was_training = predictor.training
        predictor.eval()
        compressed_bytes = 0
        input_bytes = 0
        samples = 0
        try:
            for fields_cpu in loader:
                fields = fields_cpu.to(module.device, dtype=torch.float32, non_blocking=True)
                streams, _ = encode_fields(
                    fields,
                    predictor,
                    self.error_bound,
                    radius=self.radius,
                    vertical_coords=self.vertical_coords,
                    verify_reconstruction=False,
                )
                payloads, _ = compress_structured_bitstreams(
                    streams,
                    zstd_level=self.zstd_level,
                    max_workers=self.coder_workers,
                )
                compressed_bytes += sum(len(payload) for payload in payloads)
                input_bytes += fields.numel() * fields.element_size()
                samples += int(fields.shape[0])
        finally:
            predictor.train(was_training)
        return compressed_bytes, input_bytes, samples

    def _append_metrics(self, record: dict[str, Any]) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.metrics_path.is_file()
        with self.metrics_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if not exists:
                writer.writeheader()
            writer.writerow(record)

    def on_validation_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        if trainer.sanity_checking or not self._should_run(trainer):
            return
        compressed_bytes, input_bytes, samples = self._compressed_bytes(pl_module)
        epoch = int(trainer.current_epoch)
        improved = (
            self.best_compressed_bytes is None
            or compressed_bytes < self.best_compressed_bytes
        )
        if improved:
            self.best_compressed_bytes = compressed_bytes
            self.best_epoch = epoch
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(str(self.best_checkpoint_path))
        cpr = input_bytes / compressed_bytes
        record = {
            "epoch": epoch,
            "global_step": int(trainer.global_step),
            "samples": samples,
            "input_bytes": input_bytes,
            "compressed_bytes": compressed_bytes,
            "cpr": cpr,
            "is_best": improved,
        }
        self._append_metrics(record)
        if trainer.logger is not None:
            trainer.logger.log_metrics(
                {
                    "val/coder_compressed_bytes": compressed_bytes,
                    "val/coder_cpr": cpr,
                },
                step=int(trainer.global_step),
            )
        print(
            f"coder_selection epoch={epoch} samples={samples} "
            f"compressed_bytes={compressed_bytes} cpr={cpr:.9g} best={improved}",
            flush=True,
        )


__all__ = ["CompressedBytesCheckpoint", "LatestStateCheckpoint"]
