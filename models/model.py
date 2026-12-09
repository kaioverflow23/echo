"""Static learned Lorenzo predictors.

The model deliberately contains no neural feature extractor.  Its only learned
state contains either one globally shared causal stencil (``baseline``), one
causal stencil per fixed grid position (``pw``).  Every stencil is parameterized
by a zero-sum correction so constant fields remain exact.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import torch
from torch import nn


_STANDARD_2D = (1.0, 1.0, -1.0)
_STANDARD_3D = (1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0)
_ABLATIONS = ("baseline", "pw")


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


class LearnedLorenzoPredictor(nn.Module):
    """A time-shared learned Lorenzo stencil field.

    For ``dimensions=2`` the history order is ``(N, W, NW)``.  For
    ``dimensions=3`` it is ``(Z, N, W, ZN, ZW, NW, ZNW)``.  Boundaries with
    an incomplete history keep the classical lower-dimensional Lorenzo rule;
    learned weights are used only where the complete selected stencil exists.
    ``baseline`` shares one stencil across all such points, while ``pw`` assigns
    a distinct stencil to every fixed grid position.
    """

    def __init__(
        self,
        *,
        dimensions: int,
        field_shape: tuple[int, int, int],
        ablation: str,
        Hb: int = 16,
        Wb: int = 32,
        ph: int = 2,
        pw: int = 4,
    ) -> None:
        super().__init__()
        if isinstance(dimensions, bool) or int(dimensions) not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        self.dimensions = int(dimensions)
        if ablation not in _ABLATIONS:
            raise ValueError(f"ablation must be one of {_ABLATIONS}")
        self.ablation = ablation
        if len(field_shape) != 3:
            raise ValueError("field_shape must be [L,H,W]")
        self.field_shape = tuple(
            _positive_int(value, name)
            for value, name in zip(field_shape, ("L", "H", "W"))
        )
        levels, height, width = self.field_shape
        if self.dimensions == 2 and levels != 1:
            raise ValueError("a 2D predictor requires field_shape[0] == 1")
        if self.dimensions == 3 and levels < 2:
            raise ValueError("a 3D predictor requires at least two levels")
        if height < 2 or width < 2:
            raise ValueError("learned Lorenzo requires H>=2 and W>=2")
        self.Hb = _positive_int(Hb, "Hb")
        self.Wb = _positive_int(Wb, "Wb")
        # Retained as stream geometry metadata; learned Lorenzo does not patchify.
        self.ph = _positive_int(ph, "ph")
        self.pw = _positive_int(pw, "pw")
        if self.Hb % self.ph != 0 or self.Wb % self.pw != 0:
            raise ValueError("Hb and Wb must be divisible by ph and pw")

        standard = _STANDARD_2D if self.dimensions == 2 else _STANDARD_3D
        self.register_buffer(
            "standard_weights",
            torch.tensor(standard, dtype=torch.float32),
            persistent=True,
        )
        learned_levels = 1 if self.dimensions == 2 else levels - 1
        # Boundary points retain classical lower-dimensional Lorenzo.  A
        # complete-history target either owns K-1 independent coefficients or
        # receives the globally shared baseline coefficients; the final
        # correction is minus their sum, so every stencil sums to one.
        parameter_grid = (
            (1, 1, 1)
            if self.ablation == "baseline"
            else (learned_levels, height - 1, width - 1)
        )
        self.theta = nn.Parameter(
            torch.zeros(*parameter_grid, len(standard) - 1, dtype=torch.float32)
        )

    @property
    def weights(self) -> torch.Tensor:
        correction = self.weight_correction()
        return self.standard_weights.reshape(1, 1, 1, -1) + correction

    def weight_correction(self) -> torch.Tensor:
        return torch.cat(
            (self.theta, -self.theta.sum(dim=-1, keepdim=True)),
            dim=-1,
        )

    def regularization_loss(self) -> torch.Tensor:
        """Squared distance from the classical Lorenzo stencil."""

        return self.weight_correction().square().mean()

    def smoothness_loss(self) -> torch.Tensor:
        """Mean squared coefficient difference over adjacent grid positions."""

        correction = self.weight_correction()
        terms: list[torch.Tensor] = []
        for axis in range(3):
            if correction.shape[axis] <= 1:
                continue
            left = correction.narrow(axis, 0, correction.shape[axis] - 1)
            right = correction.narrow(axis, 1, correction.shape[axis] - 1)
            terms.append((right - left).square().mean())
        if not terms:
            return correction.new_zeros(())
        return torch.stack(terms).mean()

    @staticmethod
    def _standard_prediction(reconstructed: torch.Tensor) -> torch.Tensor:
        """Classical 3D Lorenzo with natural lower-dimensional boundaries."""

        prediction = torch.zeros_like(reconstructed)
        prediction[:, 1:, :, :] = prediction[:, 1:, :, :] + reconstructed[:, :-1, :, :]
        prediction[:, :, 1:, :] = prediction[:, :, 1:, :] + reconstructed[:, :, :-1, :]
        prediction[:, :, :, 1:] = prediction[:, :, :, 1:] + reconstructed[:, :, :, :-1]
        prediction[:, 1:, 1:, :] = prediction[:, 1:, 1:, :] - reconstructed[:, :-1, :-1, :]
        prediction[:, 1:, :, 1:] = prediction[:, 1:, :, 1:] - reconstructed[:, :-1, :, :-1]
        prediction[:, :, 1:, 1:] = prediction[:, :, 1:, 1:] - reconstructed[:, :, :-1, :-1]
        prediction[:, 1:, 1:, 1:] = prediction[:, 1:, 1:, 1:] + reconstructed[:, :-1, :-1, :-1]
        return prediction

    def forward(self, reconstructed_history: torch.Tensor) -> torch.Tensor:
        """Predict every point from a detached complete reconstructed field."""

        if not isinstance(reconstructed_history, torch.Tensor):
            raise TypeError("reconstructed_history must be a torch.Tensor")
        if reconstructed_history.ndim != 4:
            raise ValueError("reconstructed_history must have shape [B,L,H,W]")
        if not reconstructed_history.is_floating_point() or reconstructed_history.is_complex():
            raise TypeError("reconstructed_history must have a real floating dtype")
        if tuple(reconstructed_history.shape[1:]) != self.field_shape:
            raise ValueError(
                f"expected field shape {self.field_shape}, got "
                f"{tuple(reconstructed_history.shape[1:])}"
            )

        prediction = self._standard_prediction(reconstructed_history)
        weights = self.weights.to(dtype=reconstructed_history.dtype)
        if self.dimensions == 2:
            history = torch.stack(
                (
                    reconstructed_history[:, :, :-1, 1:],
                    reconstructed_history[:, :, 1:, :-1],
                    reconstructed_history[:, :, :-1, :-1],
                ),
                dim=-1,
            )
            learned = (weights * history).sum(dim=-1)
            prediction[:, :, 1:, 1:] = learned
        else:
            history = torch.stack(
                (
                    reconstructed_history[:, :-1, 1:, 1:],
                    reconstructed_history[:, 1:, :-1, 1:],
                    reconstructed_history[:, 1:, 1:, :-1],
                    reconstructed_history[:, :-1, :-1, 1:],
                    reconstructed_history[:, :-1, 1:, :-1],
                    reconstructed_history[:, 1:, :-1, :-1],
                    reconstructed_history[:, :-1, :-1, :-1],
                ),
                dim=-1,
            )
            learned = (weights * history).sum(dim=-1)
            prediction[:, 1:, 1:, 1:] = learned
        return prediction

    def learned_region(self, fields: torch.Tensor) -> torch.Tensor:
        """Return the field slice whose points use learned coefficients."""

        if self.dimensions == 2:
            return fields[:, :, 1:, 1:]
        return fields[:, 1:, 1:, 1:]

    def architecture_config(self) -> dict[str, Any]:
        return {
            "model": type(self).__name__,
            "ablation": self.ablation,
            "prediction_mode": f"{self.ablation}_learned_lorenzo{self.dimensions}d",
            "dimensions": self.dimensions,
            "field_shape": self.field_shape,
            "history_terms": int(self.standard_weights.numel()),
            "trainable_parameters": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "time_shared": True,
            "position_shared": self.ablation == "baseline",
            "constant_preserving": True,
            "boundary_predictor": "classical_lorenzo",
            "Hb": self.Hb,
            "Wb": self.Wb,
            "ph": self.ph,
            "pw": self.pw,
        }


# Both ablations use one implementation and expose one canonical model type.
ECHOModel = LearnedLorenzoPredictor
ECHOPredictor = LearnedLorenzoPredictor


__all__ = ["ECHOModel", "ECHOPredictor", "LearnedLorenzoPredictor"]
