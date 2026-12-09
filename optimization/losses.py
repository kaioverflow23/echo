"""Differentiable objectives aligned with ECHO's discrete coder."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch


def straight_through_quantized_mse(
    residual: torch.Tensor,
    quantization_step: float,
) -> torch.Tensor:
    """MSE of the actual integer symbols with a straight-through gradient.

    The forward value uses the same nearest, ties-to-even rounding rule as the
    runtime quantizer.  Backpropagation treats rounding as the identity, so a
    symbol keeps a useful gradient until it crosses into a smaller-magnitude
    quantization bin.
    """

    if not isinstance(residual, torch.Tensor) or residual.ndim < 1:
        raise ValueError("residual must be a non-empty tensor")
    if not residual.is_floating_point() or residual.is_complex():
        raise TypeError("residual must have a real floating-point dtype")
    if isinstance(quantization_step, bool) or not isinstance(
        quantization_step, Real
    ):
        raise TypeError("quantization_step must be a real scalar")
    step = float(quantization_step)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("quantization_step must be finite and positive")

    normalized = residual / step
    hard_symbols = torch.round(normalized)
    straight_through_symbols = normalized + (hard_symbols - normalized).detach()
    dequantized = straight_through_symbols * step
    return dequantized.square().mean()


def soft_histogram_entropy(
    residual: torch.Tensor,
    quantization_step: float,
    *,
    symbol_radius: int = 4096,
    tail_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-timestamp soft-symbol entropy and its bounded-tail guard.

    A normalized residual is linearly assigned to its two adjacent integer
    symbols.  The resulting histogram is differentiable with respect to the
    interpolation weights and matches ECHO's one-Huffman-codebook-per-timestamp
    coding scope.  Values outside the configured histogram support receive a
    linear tail penalty so clipping cannot become a zero-gradient escape.
    """

    if not isinstance(residual, torch.Tensor) or residual.ndim < 2:
        raise ValueError("residual must have shape [B, ...]")
    if not residual.is_floating_point() or residual.is_complex():
        raise TypeError("residual must have a real floating-point dtype")
    if isinstance(quantization_step, bool) or not isinstance(
        quantization_step, Real
    ):
        raise TypeError("quantization_step must be a real scalar")
    step = float(quantization_step)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("quantization_step must be finite and positive")
    if isinstance(symbol_radius, bool) or not isinstance(symbol_radius, Integral):
        raise TypeError("symbol_radius must be an integer")
    radius = int(symbol_radius)
    if radius <= 0:
        raise ValueError("symbol_radius must be positive")
    if isinstance(tail_weight, bool) or not isinstance(tail_weight, Real):
        raise TypeError("tail_weight must be a real scalar")
    tail_weight_value = float(tail_weight)
    if not math.isfinite(tail_weight_value) or tail_weight_value < 0.0:
        raise ValueError("tail_weight must be finite and non-negative")

    normalized = residual.reshape(residual.shape[0], -1) / step
    tail_excess = torch.relu(normalized.abs() - float(radius))
    tail_penalty = tail_excess.mean()
    bounded = normalized.clamp(min=-float(radius), max=float(radius))

    lower = torch.floor(bounded)
    upper_fraction = bounded - lower
    lower_fraction = 1.0 - upper_fraction
    lower_index = (lower.to(torch.int64) + radius).clamp_(0, 2 * radius)
    upper_index = (lower_index + 1).clamp_(0, 2 * radius + 1)

    histogram = residual.new_zeros((residual.shape[0], 2 * radius + 2))
    histogram = histogram.scatter_add(1, lower_index, lower_fraction)
    histogram = histogram.scatter_add(1, upper_index, upper_fraction)
    probability = histogram / normalized.shape[1]
    entropy = -(
        probability
        * torch.log2(probability.clamp_min(1.0e-12))
    ).sum(dim=1).mean()
    loss = entropy + tail_weight_value * tail_penalty
    return loss, entropy, tail_penalty


def hard_histogram_nll(
    residual: torch.Tensor,
    quantization_step: float,
    *,
    symbol_radius: int = 4096,
    pseudocount: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact hard-symbol NLL with a centered finite-difference gradient.

    The forward value is the self-information of the same ties-to-even integer
    symbols produced by the runtime quantizer.  Histogram construction and
    symbol lookup are deliberately detached.  Backpropagation uses the centered
    difference between the two neighboring symbol code lengths, which tells a
    residual whether moving to the lower or upper adjacent quantization bin
    would reduce the current per-timestamp Huffman cost.
    """

    if not isinstance(residual, torch.Tensor) or residual.ndim < 2:
        raise ValueError("residual must have shape [B, ...]")
    if not residual.is_floating_point() or residual.is_complex():
        raise TypeError("residual must have a real floating-point dtype")
    if isinstance(quantization_step, bool) or not isinstance(
        quantization_step, Real
    ):
        raise TypeError("quantization_step must be a real scalar")
    step = float(quantization_step)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("quantization_step must be finite and positive")
    if isinstance(symbol_radius, bool) or not isinstance(symbol_radius, Integral):
        raise TypeError("symbol_radius must be an integer")
    radius = int(symbol_radius)
    if radius <= 0:
        raise ValueError("symbol_radius must be positive")
    if isinstance(pseudocount, bool) or not isinstance(pseudocount, Real):
        raise TypeError("pseudocount must be a real scalar")
    alpha = float(pseudocount)
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("pseudocount must be finite and positive")

    normalized = residual.reshape(residual.shape[0], -1) / step
    hard_symbols = torch.round(normalized.detach()).to(torch.int64)
    bounded_symbols = hard_symbols.clamp(min=-radius, max=radius)
    indices = bounded_symbols + radius
    bins = 2 * radius + 1

    histogram = residual.new_zeros((residual.shape[0], bins))
    histogram.scatter_add_(
        1,
        indices,
        torch.ones_like(indices, dtype=residual.dtype),
    )
    probability = (histogram + alpha) / (
        normalized.shape[1] + alpha * bins
    )
    code_length = -torch.log2(probability)
    hard_code_length = code_length.gather(1, indices)

    lower_indices = (indices - 1).clamp_min(0)
    upper_indices = (indices + 1).clamp_max(bins - 1)
    centered_slope = 0.5 * (
        code_length.gather(1, upper_indices)
        - code_length.gather(1, lower_indices)
    )
    hard_nll = hard_code_length.mean()
    surrogate = hard_nll + (
        (normalized - normalized.detach()) * centered_slope
    ).mean()
    return surrogate, hard_nll.detach()


__all__ = [
    "hard_histogram_nll",
    "soft_histogram_entropy",
    "straight_through_quantized_mse",
]
