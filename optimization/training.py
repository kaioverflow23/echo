"""Lightning optimization for time-shared learned Lorenzo stencils.

Every step first performs an exact, detached codec rollout with the current
weights.  The resulting reconstructed field is the teacher-forcing context.
One vectorized prediction over that frozen context then supplies gradients to
the small shared stencil; no gradient traverses quantization or causal state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral, Real
from typing import Any

try:
    import lightning.pytorch as pl
except ModuleNotFoundError:
    import pytorch_lightning as pl
import torch
from torch import nn

from models.runtime.codec import rollout_reconstructed_fields
from optimization.losses import (
    hard_histogram_nll,
    soft_histogram_entropy,
    straight_through_quantized_mse,
)


LOSS_KINDS = (
    "mse",
    "rate",
    "entropy",
    "nll",
    "qmse",
    "mse_rate",
    "mse_entropy",
    "mse_nll",
    "mse_nll_curriculum",
)


def _extract_field_batch(batch: Any) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, Mapping):
        for key in ("field", "fields", "tensor", "data", "x"):
            value = batch.get(key)
            if isinstance(value, torch.Tensor):
                return value
    if isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        if batch and isinstance(batch[0], torch.Tensor):
            return batch[0]
    raise TypeError("batch must provide a field tensor with shape [B,L,H,W]")


def _positive_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


class ECHOTrainingModule(pl.LightningModule):
    """Optimize learned Lorenzo stencils with detached closed-loop history."""

    def __init__(
        self,
        predictor: nn.Module,
        *,
        error_bound: float,
        loss_kind: str = "rate",
        max_learning_rate: float = 1.0e-3,
        weight_decay: float = 0.0,
        standard_regularization: float = 1.0e-4,
        smoothness_regularization: float = 1.0e-3,
        warmup_steps: int = 20,
        warmup_start_factor: float = 0.1,
        minimum_lr_factor: float = 0.01,
        plateau_factor: float = 0.5,
        plateau_patience: int = 1,
        plateau_threshold: float = 1.0e-3,
        soft_histogram_radius: int = 4096,
        soft_histogram_tail_weight: float = 1.0,
        auxiliary_loss_weight: float = 1.0e-2,
        curriculum_mse_min_epochs: int = 20,
        curriculum_mse_max_epochs: int = 50,
        curriculum_plateau_patience: int = 5,
        curriculum_plateau_threshold: float = 1.0e-3,
        curriculum_rate_ramp_epochs: int = 10,
        curriculum_rate_max_weight: float = 5.0e-2,
        curriculum_finetune_lr_factor: float = 0.2,
        curriculum_finetune_min_lr_factor: float = 0.02,
        radius: int | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(predictor, nn.Module):
            raise TypeError("predictor must be a torch.nn.Module")
        for name in (
            "dimensions",
            "field_shape",
            "weights",
            "learned_region",
            "regularization_loss",
            "smoothness_loss",
        ):
            if not hasattr(predictor, name):
                raise ValueError(f"predictor is missing {name}")
        self.predictor = predictor
        self.error_bound = _positive_real(error_bound, "error_bound")
        if loss_kind not in LOSS_KINDS:
            raise ValueError(f"loss_kind must be one of {LOSS_KINDS}")
        self.loss_kind = loss_kind
        self.max_learning_rate = _positive_real(max_learning_rate, "max_learning_rate")
        self.weight_decay = float(weight_decay)
        self.standard_regularization = float(standard_regularization)
        self.smoothness_regularization = float(smoothness_regularization)
        if (
            self.weight_decay < 0
            or self.standard_regularization < 0
            or self.smoothness_regularization < 0
        ):
            raise ValueError("regularization values must be non-negative")
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, Integral):
            raise TypeError("warmup_steps must be an integer")
        self.warmup_steps = int(warmup_steps)
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        self.warmup_start_factor = float(warmup_start_factor)
        self.minimum_lr_factor = float(minimum_lr_factor)
        self.plateau_factor = float(plateau_factor)
        self.plateau_patience = int(plateau_patience)
        self.plateau_threshold = float(plateau_threshold)
        if isinstance(soft_histogram_radius, bool) or not isinstance(
            soft_histogram_radius, Integral
        ):
            raise TypeError("soft_histogram_radius must be an integer")
        self.soft_histogram_radius = int(soft_histogram_radius)
        if self.soft_histogram_radius <= 0:
            raise ValueError("soft_histogram_radius must be positive")
        self.soft_histogram_tail_weight = float(soft_histogram_tail_weight)
        if (
            not math.isfinite(self.soft_histogram_tail_weight)
            or self.soft_histogram_tail_weight < 0.0
        ):
            raise ValueError(
                "soft_histogram_tail_weight must be finite and non-negative"
            )
        self.auxiliary_loss_weight = float(auxiliary_loss_weight)
        if (
            not math.isfinite(self.auxiliary_loss_weight)
            or self.auxiliary_loss_weight < 0.0
        ):
            raise ValueError("auxiliary_loss_weight must be finite and non-negative")
        integer_curriculum = {
            "curriculum_mse_min_epochs": curriculum_mse_min_epochs,
            "curriculum_mse_max_epochs": curriculum_mse_max_epochs,
            "curriculum_plateau_patience": curriculum_plateau_patience,
            "curriculum_rate_ramp_epochs": curriculum_rate_ramp_epochs,
        }
        for name, value in integer_curriculum.items():
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer")
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")
        self.curriculum_mse_min_epochs = int(curriculum_mse_min_epochs)
        self.curriculum_mse_max_epochs = int(curriculum_mse_max_epochs)
        self.curriculum_plateau_patience = int(curriculum_plateau_patience)
        self.curriculum_rate_ramp_epochs = int(curriculum_rate_ramp_epochs)
        if self.curriculum_mse_max_epochs < self.curriculum_mse_min_epochs:
            raise ValueError("curriculum_mse_max_epochs must be >= minimum")
        self.curriculum_plateau_threshold = float(curriculum_plateau_threshold)
        self.curriculum_rate_max_weight = float(curriculum_rate_max_weight)
        self.curriculum_finetune_lr_factor = float(curriculum_finetune_lr_factor)
        self.curriculum_finetune_min_lr_factor = float(
            curriculum_finetune_min_lr_factor
        )
        for name in (
            "curriculum_plateau_threshold",
            "curriculum_rate_max_weight",
            "curriculum_finetune_lr_factor",
            "curriculum_finetune_min_lr_factor",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.curriculum_plateau_threshold >= 1.0:
            raise ValueError("curriculum_plateau_threshold must be less than one")
        if self.curriculum_finetune_lr_factor > 1.0:
            raise ValueError("curriculum_finetune_lr_factor must be <= 1")
        if self.curriculum_finetune_min_lr_factor > self.curriculum_finetune_lr_factor:
            raise ValueError("curriculum minimum lr factor exceeds its start factor")
        self.curriculum_stage = 0
        self.curriculum_transition_step = -1
        self.curriculum_ramp_steps = 1
        self.curriculum_finetune_steps = 1
        self.curriculum_mse_reference = math.nan
        self.curriculum_nll_reference = math.nan
        self.curriculum_best_mse = math.inf
        self.curriculum_best_nll = math.nan
        self.curriculum_bad_epochs = 0
        self._curriculum_best_predictor_state: dict[str, torch.Tensor] | None = None
        self.radius = radius
        self.automatic_optimization = False
        self.save_hyperparameters(ignore=("predictor",))

    @property
    def validation_metric(self) -> str:
        """Primary metric used by checkpointing and plateau scheduling."""

        return {
            "mse": "val/residual_mse",
            "rate": "val/rate_proxy",
            "entropy": "val/entropy_loss",
            "nll": "val/hard_nll",
            "qmse": "val/quantized_mse",
            "mse_rate": "val/objective",
            "mse_entropy": "val/objective",
            "mse_nll": "val/objective",
            "mse_nll_curriculum": "val/residual_mse",
        }[self.loss_kind]

    def forward(self, reconstructed_history: torch.Tensor) -> torch.Tensor:
        return self.predictor(reconstructed_history)

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.AdamW(
            self.predictor.parameters(),
            lr=self.max_learning_rate,
            weight_decay=self.weight_decay,
        )
        if self.loss_kind == "mse_nll_curriculum":
            return optimizer
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=self.warmup_start_factor,
            end_factor=1.0,
            total_iters=max(1, self.warmup_steps),
        )
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.plateau_factor,
            patience=self.plateau_patience,
            threshold=self.plateau_threshold,
            threshold_mode="rel",
            min_lr=self.minimum_lr_factor * self.max_learning_rate,
        )
        return [optimizer], [warmup, plateau]

    def _curriculum_weights(self) -> tuple[float, float]:
        """Return dimensionless lambda and its scale-adjusted NLL coefficient."""

        if self.loss_kind != "mse_nll_curriculum" or self.curriculum_stage == 0:
            return 0.0, 0.0
        elapsed = max(0, int(self.global_step) - self.curriculum_transition_step)
        progress = min(1.0, elapsed / max(1, self.curriculum_ramp_steps))
        rate_weight = self.curriculum_rate_max_weight * 0.5 * (
            1.0 - math.cos(math.pi * progress)
        )
        scale = self.curriculum_mse_reference / max(
            self.curriculum_nll_reference, 1.0e-12
        )
        return rate_weight, rate_weight * scale

    def _set_curriculum_learning_rate(self, optimizer: Any) -> None:
        step = int(self.global_step)
        if self.curriculum_stage == 0:
            if self.warmup_steps <= 1:
                factor = 1.0
            else:
                factor = self.warmup_start_factor + (
                    1.0 - self.warmup_start_factor
                ) * min(step, self.warmup_steps - 1) / (self.warmup_steps - 1)
        else:
            elapsed = max(0, step - self.curriculum_transition_step)
            progress = min(1.0, elapsed / max(1, self.curriculum_finetune_steps))
            start = self.curriculum_finetune_lr_factor
            stop = self.curriculum_finetune_min_lr_factor
            factor = stop + 0.5 * (start - stop) * (
                1.0 + math.cos(math.pi * progress)
            )
        learning_rate = self.max_learning_rate * factor
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

    def _transition_to_rate_finetuning(self) -> None:
        if self._curriculum_best_predictor_state is None:
            raise RuntimeError("curriculum has no best MSE state to restore")
        self.predictor.load_state_dict(
            self._curriculum_best_predictor_state,
            strict=True,
        )
        self._curriculum_best_predictor_state = None
        self.curriculum_stage = 1
        self.curriculum_transition_step = int(self.global_step)
        batches = max(1, int(self.trainer.num_training_batches))
        self.curriculum_ramp_steps = self.curriculum_rate_ramp_epochs * batches
        remaining = max(
            1,
            (int(self.trainer.max_epochs) - int(self.current_epoch) - 1) * batches,
        )
        self.curriculum_finetune_steps = remaining
        self.curriculum_mse_reference = self.curriculum_best_mse
        self.curriculum_nll_reference = self.curriculum_best_nll
        optimizer = self.optimizers()
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        raw_optimizer.state.clear()
        self._set_curriculum_learning_rate(optimizer)
        print(
            "curriculum_transition "
            f"epoch={int(self.current_epoch)} step={self.curriculum_transition_step} "
            f"mse_reference={self.curriculum_mse_reference:.9g} "
            f"nll_reference={self.curriculum_nll_reference:.9g} "
            f"ramp_steps={self.curriculum_ramp_steps}",
            flush=True,
        )

    def _place_fields(self, fields: torch.Tensor) -> torch.Tensor:
        if not isinstance(fields, torch.Tensor) or fields.ndim != 4:
            raise ValueError("fields must have shape [B,L,H,W]")
        anchor = next(self.predictor.parameters())
        result = fields.detach().to(device=anchor.device, dtype=anchor.dtype)
        if tuple(result.shape[1:]) != tuple(self.predictor.field_shape):
            raise ValueError("field shape does not match the learned Lorenzo predictor")
        return result

    def _losses(self, fields: torch.Tensor) -> dict[str, torch.Tensor]:
        fields = self._place_fields(fields)
        with torch.no_grad():
            reconstruction = rollout_reconstructed_fields(
                fields, self.predictor, self.error_bound
            )
        prediction = self.predictor(reconstruction.detach())
        full_residual = fields - prediction
        target = self.predictor.learned_region(fields)
        learned_prediction = self.predictor.learned_region(prediction)
        residual = target - learned_prediction
        # A compact universal-code proxy measured in approximate bits.  The
        # exact C++ Huffman+Zstd byte count remains a validation metric, not a
        # differentiable training operation.
        step = 2.0 * self.error_bound
        rate_proxy = torch.log1p(residual.abs() / step).mean() / math.log(2.0)
        residual_mse = residual.square().mean()
        quantized_mse = (
            straight_through_quantized_mse(residual, step)
            if self.loss_kind == "qmse"
            else residual.new_zeros(())
        )
        if self.loss_kind in ("entropy", "mse_entropy"):
            entropy_loss, soft_entropy, histogram_tail = soft_histogram_entropy(
                full_residual,
                step,
                symbol_radius=self.soft_histogram_radius,
                tail_weight=self.soft_histogram_tail_weight,
            )
        else:
            entropy_loss = residual.new_zeros(())
            soft_entropy = residual.new_zeros(())
            histogram_tail = residual.new_zeros(())
        if self.loss_kind in ("nll", "mse_nll", "mse_nll_curriculum"):
            nll_loss, hard_nll = hard_histogram_nll(
                full_residual,
                step,
                symbol_radius=self.soft_histogram_radius,
            )
        else:
            nll_loss = residual.new_zeros(())
            hard_nll = residual.new_zeros(())
        standard_regularization = self.predictor.regularization_loss()
        smoothness_regularization = self.predictor.smoothness_loss()
        rate_weight, effective_nll_coefficient = self._curriculum_weights()
        primary_data_loss = {
            "mse": residual_mse,
            "rate": rate_proxy,
            "entropy": entropy_loss,
            "nll": nll_loss,
            "qmse": quantized_mse,
            "mse_rate": residual_mse + self.auxiliary_loss_weight * rate_proxy,
            "mse_entropy": (
                residual_mse + self.auxiliary_loss_weight * entropy_loss
            ),
            "mse_nll": residual_mse + self.auxiliary_loss_weight * nll_loss,
            "mse_nll_curriculum": (
                residual_mse + effective_nll_coefficient * nll_loss
            ),
        }[self.loss_kind]
        objective = primary_data_loss
        if self.loss_kind != "mse_nll_curriculum":
            objective = (
                objective
                + self.standard_regularization * standard_regularization
                + self.smoothness_regularization * smoothness_regularization
            )
        return {
            "objective": objective,
            "data_loss": primary_data_loss,
            "rate_proxy": rate_proxy,
            "residual_mse": residual_mse,
            "quantized_mse": quantized_mse,
            "entropy_loss": entropy_loss,
            "hard_nll": hard_nll,
            "rate_weight": residual.new_tensor(rate_weight),
            "effective_nll_coefficient": residual.new_tensor(
                effective_nll_coefficient
            ),
            "curriculum_stage": residual.new_tensor(float(self.curriculum_stage)),
            "soft_entropy": soft_entropy,
            "histogram_tail": histogram_tail,
            "standard_regularization": standard_regularization,
            "smoothness_regularization": smoothness_regularization,
        }

    def _log_weights(self, prefix: str, *, on_step: bool, on_epoch: bool) -> None:
        weights = self.predictor.weights
        for name, value in (
            ("weight_mean", weights.mean()),
            ("weight_std", weights.std()),
            ("weight_min", weights.amin()),
            ("weight_max", weights.amax()),
            ("standard_regularization", self.predictor.regularization_loss()),
            ("smoothness_regularization", self.predictor.smoothness_loss()),
        ):
            self.log(
                f"{prefix}/{name}", value,
                on_step=on_step, on_epoch=on_epoch, prog_bar=False,
            )
        for index in range(weights.shape[-1]):
            self.log(
                f"{prefix}/coefficient_{index}_mean",
                weights[..., index].mean(),
                on_step=on_step,
                on_epoch=on_epoch,
                prog_bar=False,
            )

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        fields = _extract_field_batch(batch)
        optimizer = self.optimizers()
        if self.loss_kind == "mse_nll_curriculum":
            self._set_curriculum_learning_rate(optimizer)
        optimizer.zero_grad()
        losses = self._losses(fields)
        self.manual_backward(losses["objective"])
        optimizer.step()
        if self.loss_kind != "mse_nll_curriculum":
            warmup, _ = self.lr_schedulers()
            if self.warmup_steps > 0 and warmup.last_epoch < self.warmup_steps:
                warmup.step()
        self.log("train/objective", losses["objective"], on_step=True, on_epoch=True, prog_bar=True, batch_size=fields.shape[0])
        self.log("train/data_loss", losses["data_loss"], on_step=True, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("train/rate_proxy", losses["rate_proxy"], on_step=True, on_epoch=True, prog_bar=True, batch_size=fields.shape[0])
        self.log("train/residual_mse", losses["residual_mse"], on_step=True, on_epoch=True, prog_bar=True, batch_size=fields.shape[0])
        self.log("train/quantized_mse", losses["quantized_mse"], on_step=True, on_epoch=True, prog_bar=self.loss_kind == "qmse", batch_size=fields.shape[0])
        self.log("train/entropy_loss", losses["entropy_loss"], on_step=True, on_epoch=True, prog_bar=self.loss_kind == "entropy", batch_size=fields.shape[0])
        self.log("train/hard_nll", losses["hard_nll"], on_step=True, on_epoch=True, prog_bar=self.loss_kind == "nll", batch_size=fields.shape[0])
        self.log("train/rate_weight", losses["rate_weight"], on_step=True, on_epoch=False, prog_bar=self.loss_kind == "mse_nll_curriculum", batch_size=fields.shape[0])
        self.log("train/effective_nll_coefficient", losses["effective_nll_coefficient"], on_step=True, on_epoch=False, prog_bar=False, batch_size=fields.shape[0])
        self.log("train/training_stage", losses["curriculum_stage"], on_step=True, on_epoch=False, prog_bar=False, batch_size=fields.shape[0])
        self.log("train/soft_entropy", losses["soft_entropy"], on_step=True, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("train/histogram_tail", losses["histogram_tail"], on_step=True, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("train/lr", optimizer.param_groups[0]["lr"], on_step=True, on_epoch=False)
        self._log_weights("train", on_step=False, on_epoch=True)
        return losses["objective"].detach()

    @torch.no_grad()
    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        fields = _extract_field_batch(batch)
        losses = self._losses(fields)
        self.log("val/objective", losses["objective"], on_step=False, on_epoch=True, prog_bar=True, batch_size=fields.shape[0])
        self.log("val/data_loss", losses["data_loss"], on_step=False, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("val/rate_proxy", losses["rate_proxy"], on_step=False, on_epoch=True, prog_bar=True, batch_size=fields.shape[0])
        self.log("val/residual_mse", losses["residual_mse"], on_step=False, on_epoch=True, prog_bar=True, batch_size=fields.shape[0])
        self.log("val/quantized_mse", losses["quantized_mse"], on_step=False, on_epoch=True, prog_bar=self.loss_kind == "qmse", batch_size=fields.shape[0])
        self.log("val/entropy_loss", losses["entropy_loss"], on_step=False, on_epoch=True, prog_bar=self.loss_kind == "entropy", batch_size=fields.shape[0])
        self.log("val/hard_nll", losses["hard_nll"], on_step=False, on_epoch=True, prog_bar=self.loss_kind == "nll", batch_size=fields.shape[0])
        self.log("val/rate_weight", losses["rate_weight"], on_step=False, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("val/effective_nll_coefficient", losses["effective_nll_coefficient"], on_step=False, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("val/training_stage", losses["curriculum_stage"], on_step=False, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("val/soft_entropy", losses["soft_entropy"], on_step=False, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self.log("val/histogram_tail", losses["histogram_tail"], on_step=False, on_epoch=True, prog_bar=False, batch_size=fields.shape[0])
        self._log_weights("val", on_step=False, on_epoch=True)
        return losses["objective"]

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            return
        if self.loss_kind == "mse_nll_curriculum":
            if self.curriculum_stage != 0:
                return
            mse_metric = self.trainer.callback_metrics.get("val/residual_mse")
            nll_metric = self.trainer.callback_metrics.get("val/hard_nll")
            if mse_metric is None or nll_metric is None:
                raise RuntimeError("curriculum validation metrics are unavailable")
            mse = float(mse_metric.detach().cpu())
            nll = float(nll_metric.detach().cpu())
            improved = mse < self.curriculum_best_mse * (
                1.0 - self.curriculum_plateau_threshold
            )
            if improved:
                self.curriculum_best_mse = mse
                self.curriculum_best_nll = nll
                self.curriculum_bad_epochs = 0
                self._curriculum_best_predictor_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.predictor.state_dict().items()
                }
            else:
                self.curriculum_bad_epochs += 1
            completed_epochs = int(self.current_epoch) + 1
            reached_plateau = (
                completed_epochs >= self.curriculum_mse_min_epochs
                and self.curriculum_bad_epochs >= self.curriculum_plateau_patience
            )
            reached_limit = completed_epochs >= self.curriculum_mse_max_epochs
            if reached_plateau or reached_limit:
                self._transition_to_rate_finetuning()
            return
        warmup, plateau = self.lr_schedulers()
        if self.warmup_steps > 0 and warmup.last_epoch < self.warmup_steps:
            return
        metric = self.trainer.callback_metrics.get(self.validation_metric)
        if metric is None:
            raise RuntimeError(f"{self.validation_metric} is unavailable")
        plateau.step(metric)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["mse_nll_curriculum"] = {
            "stage": self.curriculum_stage,
            "transition_step": self.curriculum_transition_step,
            "ramp_steps": self.curriculum_ramp_steps,
            "finetune_steps": self.curriculum_finetune_steps,
            "mse_reference": self.curriculum_mse_reference,
            "nll_reference": self.curriculum_nll_reference,
            "best_mse": self.curriculum_best_mse,
            "best_nll": self.curriculum_best_nll,
            "bad_epochs": self.curriculum_bad_epochs,
            "best_predictor_state": self._curriculum_best_predictor_state,
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        state = checkpoint.get("mse_nll_curriculum")
        if not isinstance(state, dict):
            return
        self.curriculum_stage = int(state.get("stage", 0))
        self.curriculum_transition_step = int(state.get("transition_step", -1))
        self.curriculum_ramp_steps = int(state.get("ramp_steps", 1))
        self.curriculum_finetune_steps = int(state.get("finetune_steps", 1))
        self.curriculum_mse_reference = float(state.get("mse_reference", math.nan))
        self.curriculum_nll_reference = float(state.get("nll_reference", math.nan))
        self.curriculum_best_mse = float(state.get("best_mse", math.inf))
        self.curriculum_best_nll = float(state.get("best_nll", math.nan))
        self.curriculum_bad_epochs = int(state.get("bad_epochs", 0))
        best_state = state.get("best_predictor_state")
        self._curriculum_best_predictor_state = (
            best_state if isinstance(best_state, dict) else None
        )


ClimateCausalTrainingModule = ECHOTrainingModule
ClimateCausalLightningModule = ECHOTrainingModule


__all__ = [
    "ECHOTrainingModule",
    "ClimateCausalLightningModule",
    "ClimateCausalTrainingModule",
    "LOSS_KINDS",
]
