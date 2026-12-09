"""Fused GPU closed-loop rollout for position-wise learned Lorenzo stencils."""

from __future__ import annotations

import math
from numbers import Real
import os
from pathlib import Path
import sys

import torch


def _expose_packed_conda_headers() -> None:
    """Let Triton's host-stub compiler find headers shipped by conda-pack."""

    include_dir = Path(sys.prefix) / "include"
    if not (include_dir / "crypt.h").is_file():
        return
    current = [entry for entry in os.environ.get("CPATH", "").split(os.pathsep) if entry]
    include_text = str(include_dir)
    if include_text not in current:
        os.environ["CPATH"] = os.pathsep.join([include_text, *current])


_expose_packed_conda_headers()

_conda_ptxas = Path(sys.prefix) / "bin" / "ptxas"
if "TRITON_PTXAS_PATH" not in os.environ and _conda_ptxas.is_file():
    os.environ["TRITON_PTXAS_PATH"] = str(_conda_ptxas)

import triton
import triton.language as tl
try:
    from triton.language.extra import libdevice
except (ImportError, ModuleNotFoundError):
    libdevice = tl.libdevice

from .quantizer import QuantizedResidual


_ERROR_BOUND_STEP_CACHE: dict[tuple[str, int | None, float], torch.Tensor] = {}


if hasattr(tl, "inline_asm_elementwise"):
    @triton.jit
    def _add_rn_f32(left, right):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [left, right],
            dtype=tl.float32, is_pure=True, pack=1,
        )


    @triton.jit
    def _sub_rn_f32(left, right):
        return tl.inline_asm_elementwise(
            "sub.rn.f32 $0, $1, $2;", "=f,f,f", [left, right],
            dtype=tl.float32, is_pure=True, pack=1,
        )


    @triton.jit
    def _mul_rn_f32(left, right):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [left, right],
            dtype=tl.float32, is_pure=True, pack=1,
        )
else:
    @triton.jit
    def _add_rn_f32(left, right):
        return left + right


    @triton.jit
    def _sub_rn_f32(left, right):
        return left - right


    @triton.jit
    def _mul_rn_f32(left, right):
        return left * right


@triton.jit
def _standard_prediction(
    predecessor_z,
    predecessor_y,
    predecessor_x,
    predecessor_zy,
    predecessor_zx,
    predecessor_yx,
    predecessor_zyx,
):
    standard = _add_rn_f32(predecessor_z, predecessor_y)
    standard = _add_rn_f32(standard, predecessor_x)
    standard = _sub_rn_f32(standard, predecessor_zy)
    standard = _sub_rn_f32(standard, predecessor_zx)
    standard = _sub_rn_f32(standard, predecessor_yx)
    standard = _add_rn_f32(standard, predecessor_zyx)
    return standard


@triton.jit
def _prediction_2d(
    predecessor_z,
    predecessor_y,
    predecessor_x,
    predecessor_zy,
    predecessor_zx,
    predecessor_yx,
    predecessor_zyx,
    weights_ptr,
    weight_offset,
    learned_valid,
):
    standard = _standard_prediction(
        predecessor_z, predecessor_y, predecessor_x, predecessor_zy,
        predecessor_zx, predecessor_yx, predecessor_zyx,
    )
    weight_0 = tl.load(weights_ptr + weight_offset + 0, mask=learned_valid, other=0.0)
    weight_1 = tl.load(weights_ptr + weight_offset + 1, mask=learned_valid, other=0.0)
    weight_2 = tl.load(weights_ptr + weight_offset + 2, mask=learned_valid, other=0.0)
    learned = _mul_rn_f32(weight_0, predecessor_y)
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_1, predecessor_x))
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_2, predecessor_yx))
    return tl.where(learned_valid, learned, standard)


@triton.jit
def _prediction_3d(
    predecessor_z,
    predecessor_y,
    predecessor_x,
    predecessor_zy,
    predecessor_zx,
    predecessor_yx,
    predecessor_zyx,
    weights_ptr,
    weight_offset,
    learned_valid,
):
    standard = _standard_prediction(
        predecessor_z, predecessor_y, predecessor_x, predecessor_zy,
        predecessor_zx, predecessor_yx, predecessor_zyx,
    )
    weight_0 = tl.load(weights_ptr + weight_offset + 0, mask=learned_valid, other=0.0)
    weight_1 = tl.load(weights_ptr + weight_offset + 1, mask=learned_valid, other=0.0)
    weight_2 = tl.load(weights_ptr + weight_offset + 2, mask=learned_valid, other=0.0)
    weight_3 = tl.load(weights_ptr + weight_offset + 3, mask=learned_valid, other=0.0)
    weight_4 = tl.load(weights_ptr + weight_offset + 4, mask=learned_valid, other=0.0)
    weight_5 = tl.load(weights_ptr + weight_offset + 5, mask=learned_valid, other=0.0)
    weight_6 = tl.load(weights_ptr + weight_offset + 6, mask=learned_valid, other=0.0)
    learned = _mul_rn_f32(weight_0, predecessor_z)
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_1, predecessor_y))
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_2, predecessor_x))
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_3, predecessor_zy))
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_4, predecessor_zx))
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_5, predecessor_yx))
    learned = _add_rn_f32(learned, _mul_rn_f32(weight_6, predecessor_zyx))
    return tl.where(learned_valid, learned, standard)


@triton.jit
def _learned_lorenzo_encode_kernel(
    target_ptr,
    context_ptr,
    context_valid_ptr,
    validity_ptr,
    weights_ptr,
    state_ptr,
    prediction_ptr,
    symbol_ptr,
    unpred_ptr,
    step_ptr,
    LEVELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    POINTS: tl.constexpr,
    STATE_POINTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DIMENSIONS: tl.constexpr,
    STORE_ENCODING: tl.constexpr,
    STRICT_UNPRED: tl.constexpr,
):
    sample = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    point_mask = offsets < POINTS
    plane = HEIGHT * WIDTH
    level = offsets // plane
    remainder = offsets - level * plane
    row = remainder // WIDTH
    column = remainder - row * WIDTH
    state_width = WIDTH + 1
    state_plane = (HEIGHT + 1) * state_width
    state_sample_offset = sample * STATE_POINTS
    current_state = (
        state_sample_offset + (level + 1) * state_plane
        + (row + 1) * state_width + column + 1
    )
    point_offsets = sample * POINTS + offsets

    left_mask = point_mask & (column == 0)
    left_context_offset = sample * 3 * POINTS + level * plane + row * WIDTH + WIDTH - 1
    left_value = tl.load(context_ptr + left_context_offset, mask=left_mask, other=0.0)
    left_valid = tl.load(
        context_valid_ptr + left_context_offset, mask=left_mask, other=0
    ).to(tl.int1)
    tl.store(
        state_ptr + state_sample_offset + (level + 1) * state_plane + (row + 1) * state_width,
        tl.where(left_valid, left_value, 0.0), mask=left_mask,
    )

    top_mask = point_mask & (row == 0)
    top_context_offset = (
        sample * 3 * POINTS + POINTS + level * plane
        + (HEIGHT - 1) * WIDTH + column
    )
    top_value = tl.load(context_ptr + top_context_offset, mask=top_mask, other=0.0)
    top_valid = tl.load(
        context_valid_ptr + top_context_offset, mask=top_mask, other=0
    ).to(tl.int1)
    tl.store(
        state_ptr + state_sample_offset + (level + 1) * state_plane + column + 1,
        tl.where(top_valid, top_value, 0.0), mask=top_mask,
    )

    corner_mask = point_mask & (row == 0) & (column == 0)
    corner_context_offset = (
        sample * 3 * POINTS + 2 * POINTS + level * plane
        + (HEIGHT - 1) * WIDTH + WIDTH - 1
    )
    corner_value = tl.load(context_ptr + corner_context_offset, mask=corner_mask, other=0.0)
    corner_valid = tl.load(
        context_valid_ptr + corner_context_offset, mask=corner_mask, other=0
    ).to(tl.int1)
    tl.store(
        state_ptr + state_sample_offset + (level + 1) * state_plane,
        tl.where(corner_valid, corner_value, 0.0), mask=corner_mask,
    )
    tl.debug_barrier()

    valid = tl.load(validity_ptr + point_offsets, mask=point_mask, other=0).to(tl.int1)
    target = tl.load(target_ptr + point_offsets, mask=point_mask, other=0.0)
    for stage in range(LEVELS + HEIGHT + WIDTH - 2):
        active = point_mask & valid & (level + row + column == stage)
        predecessor_z = tl.load(state_ptr + current_state - state_plane, mask=active, other=0.0)
        predecessor_y = tl.load(state_ptr + current_state - state_width, mask=active, other=0.0)
        predecessor_x = tl.load(state_ptr + current_state - 1, mask=active, other=0.0)
        predecessor_zy = tl.load(state_ptr + current_state - state_plane - state_width, mask=active, other=0.0)
        predecessor_zx = tl.load(state_ptr + current_state - state_plane - 1, mask=active, other=0.0)
        predecessor_yx = tl.load(state_ptr + current_state - state_width - 1, mask=active, other=0.0)
        predecessor_zyx = tl.load(
            state_ptr + current_state - state_plane - state_width - 1,
            mask=active, other=0.0,
        )
        complete_x = (column > 0) | left_valid
        complete_y = (row > 0) | top_valid
        if DIMENSIONS == 2:
            learned_valid = active & complete_y & complete_x
            weight_offset = offsets * 3
        else:
            learned_valid = active & (level > 0) & complete_y & complete_x
            weight_offset = offsets * 7
        if DIMENSIONS == 2:
            prediction = _prediction_2d(
                predecessor_z, predecessor_y, predecessor_x, predecessor_zy,
                predecessor_zx, predecessor_yx, predecessor_zyx, weights_ptr,
                weight_offset, learned_valid,
            )
        else:
            prediction = _prediction_3d(
                predecessor_z, predecessor_y, predecessor_x, predecessor_zy,
                predecessor_zx, predecessor_yx, predecessor_zyx, weights_ptr,
                weight_offset, learned_valid,
            )
        residual = _sub_rn_f32(target, prediction)
        step_f64 = tl.load(step_ptr)
        quantized = libdevice.nearbyint(residual.to(tl.float64) / step_f64).to(tl.int64)
        quantized_residual = _mul_rn_f32(
            quantized.to(tl.float32), step_f64.to(tl.float32)
        )
        reconstructed = _add_rn_f32(prediction, quantized_residual)
        if STRICT_UNPRED:
            error = tl.abs(target.to(tl.float64) - reconstructed.to(tl.float64))
            unpred = active & (error > 0.5 * step_f64)
            committed = tl.where(unpred, target, reconstructed)
        else:
            unpred = active & False
            committed = reconstructed
        tl.store(prediction_ptr + point_offsets, prediction, mask=active)
        tl.store(state_ptr + current_state, committed, mask=active)
        if STORE_ENCODING:
            tl.store(symbol_ptr + point_offsets, quantized, mask=active)
            tl.store(unpred_ptr + point_offsets, unpred, mask=active)
        tl.debug_barrier()


@triton.jit
def _learned_lorenzo_decode_kernel(
    symbol_ptr,
    unpred_mask_ptr,
    unpred_value_ptr,
    context_ptr,
    context_valid_ptr,
    validity_ptr,
    weights_ptr,
    state_ptr,
    step_ptr,
    LEVELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    POINTS: tl.constexpr,
    STATE_POINTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DIMENSIONS: tl.constexpr,
):
    sample = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    point_mask = offsets < POINTS
    plane = HEIGHT * WIDTH
    level = offsets // plane
    remainder = offsets - level * plane
    row = remainder // WIDTH
    column = remainder - row * WIDTH
    state_width = WIDTH + 1
    state_plane = (HEIGHT + 1) * state_width
    state_sample_offset = sample * STATE_POINTS
    current_state = (
        state_sample_offset + (level + 1) * state_plane
        + (row + 1) * state_width + column + 1
    )
    point_offsets = sample * POINTS + offsets

    left_mask = point_mask & (column == 0)
    left_context_offset = sample * 3 * POINTS + level * plane + row * WIDTH + WIDTH - 1
    left_value = tl.load(context_ptr + left_context_offset, mask=left_mask, other=0.0)
    left_valid = tl.load(context_valid_ptr + left_context_offset, mask=left_mask, other=0).to(tl.int1)
    tl.store(
        state_ptr + state_sample_offset + (level + 1) * state_plane + (row + 1) * state_width,
        tl.where(left_valid, left_value, 0.0), mask=left_mask,
    )
    top_mask = point_mask & (row == 0)
    top_context_offset = sample * 3 * POINTS + POINTS + level * plane + (HEIGHT - 1) * WIDTH + column
    top_value = tl.load(context_ptr + top_context_offset, mask=top_mask, other=0.0)
    top_valid = tl.load(context_valid_ptr + top_context_offset, mask=top_mask, other=0).to(tl.int1)
    tl.store(
        state_ptr + state_sample_offset + (level + 1) * state_plane + column + 1,
        tl.where(top_valid, top_value, 0.0), mask=top_mask,
    )
    corner_mask = point_mask & (row == 0) & (column == 0)
    corner_context_offset = sample * 3 * POINTS + 2 * POINTS + level * plane + (HEIGHT - 1) * WIDTH + WIDTH - 1
    corner_value = tl.load(context_ptr + corner_context_offset, mask=corner_mask, other=0.0)
    corner_valid = tl.load(context_valid_ptr + corner_context_offset, mask=corner_mask, other=0).to(tl.int1)
    tl.store(
        state_ptr + state_sample_offset + (level + 1) * state_plane,
        tl.where(corner_valid, corner_value, 0.0), mask=corner_mask,
    )
    tl.debug_barrier()

    valid = tl.load(validity_ptr + point_offsets, mask=point_mask, other=0).to(tl.int1)
    quantized = tl.load(symbol_ptr + point_offsets, mask=point_mask, other=0)
    is_unpred = tl.load(unpred_mask_ptr + point_offsets, mask=point_mask, other=0).to(tl.int1)
    unpred_value = tl.load(unpred_value_ptr + point_offsets, mask=point_mask, other=0.0)
    for stage in range(LEVELS + HEIGHT + WIDTH - 2):
        active = point_mask & valid & (level + row + column == stage)
        predecessor_z = tl.load(state_ptr + current_state - state_plane, mask=active, other=0.0)
        predecessor_y = tl.load(state_ptr + current_state - state_width, mask=active, other=0.0)
        predecessor_x = tl.load(state_ptr + current_state - 1, mask=active, other=0.0)
        predecessor_zy = tl.load(state_ptr + current_state - state_plane - state_width, mask=active, other=0.0)
        predecessor_zx = tl.load(state_ptr + current_state - state_plane - 1, mask=active, other=0.0)
        predecessor_yx = tl.load(state_ptr + current_state - state_width - 1, mask=active, other=0.0)
        predecessor_zyx = tl.load(
            state_ptr + current_state - state_plane - state_width - 1,
            mask=active, other=0.0,
        )
        complete_x = (column > 0) | left_valid
        complete_y = (row > 0) | top_valid
        if DIMENSIONS == 2:
            learned_valid = active & complete_y & complete_x
            weight_offset = offsets * 3
        else:
            learned_valid = active & (level > 0) & complete_y & complete_x
            weight_offset = offsets * 7
        if DIMENSIONS == 2:
            prediction = _prediction_2d(
                predecessor_z, predecessor_y, predecessor_x, predecessor_zy,
                predecessor_zx, predecessor_yx, predecessor_zyx, weights_ptr,
                weight_offset, learned_valid,
            )
        else:
            prediction = _prediction_3d(
                predecessor_z, predecessor_y, predecessor_x, predecessor_zy,
                predecessor_zx, predecessor_yx, predecessor_zyx, weights_ptr,
                weight_offset, learned_valid,
            )
        step_f32 = tl.load(step_ptr).to(tl.float32)
        reconstructed = _add_rn_f32(
            prediction, _mul_rn_f32(quantized.to(tl.float32), step_f32)
        )
        committed = tl.where(is_unpred, unpred_value, reconstructed)
        tl.store(state_ptr + current_state, committed, mask=active)
        tl.debug_barrier()


def _positive_error_bound(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("error_bound must be a real scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("error_bound must be finite and positive")
    return result


def _cached_error_bound_step(device: torch.device, error_bound: float) -> torch.Tensor:
    key = (device.type, device.index, error_bound)
    cached = _ERROR_BOUND_STEP_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(2.0 * error_bound, device=device, dtype=torch.float64)
        _ERROR_BOUND_STEP_CACHE[key] = cached
    return cached


def _expanded_validity(blocks: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    batch, levels, height, width = blocks.shape
    if valid_mask.shape == (height, width):
        result = valid_mask[None, None].expand(blocks.shape)
    elif valid_mask.shape == (batch, height, width):
        result = valid_mask[:, None].expand(blocks.shape)
    elif valid_mask.shape == blocks.shape:
        result = valid_mask
    else:
        raise ValueError("valid_mask must have shape [H,W], [B,H,W], or [B,L,H,W]")
    return result.to(device=blocks.device, dtype=torch.bool).contiguous()


def _validate_common(
    blocks: torch.Tensor,
    context_blocks: torch.Tensor,
    context_valid_mask: torch.Tensor,
    weights: torch.Tensor,
    dimensions: int,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(blocks, torch.Tensor) or blocks.ndim != 4:
        raise ValueError("blocks must have shape [B,L,H,W]")
    if blocks.device.type != "cuda" or blocks.dtype != torch.float32:
        raise TypeError("fused learned Lorenzo requires CUDA float32 blocks")
    if dimensions not in (2, 3):
        raise ValueError("dimensions must be 2 or 3")
    if dimensions == 2 and blocks.shape[1] != 1:
        raise ValueError("2D learned Lorenzo requires L=1")
    if dimensions == 3 and blocks.shape[1] < 2:
        raise ValueError("3D learned Lorenzo requires L>=2")
    expected_context = (blocks.shape[0], 3, *blocks.shape[1:])
    if tuple(context_blocks.shape) != expected_context:
        raise ValueError(f"context_blocks must have shape {expected_context}")
    if context_valid_mask.shape != context_blocks.shape:
        raise ValueError("context_valid_mask must match context_blocks")
    if context_blocks.device != blocks.device or context_blocks.dtype != blocks.dtype:
        raise ValueError("blocks and context_blocks must share device and dtype")
    terms = 3 if dimensions == 2 else 7
    expected_shape = (*blocks.shape[1:], terms)
    if tuple(weights.shape) != expected_shape:
        raise ValueError(f"weights must have shape {expected_shape}")
    weights = weights.detach().to(device=blocks.device, dtype=torch.float32).contiguous()
    validity = _expanded_validity(blocks, valid_mask)
    return (
        blocks.contiguous(), context_blocks.contiguous(),
        context_valid_mask.to(device=blocks.device, dtype=torch.bool).contiguous(),
        weights, validity,
    )


def _launch_encode(
    blocks: torch.Tensor,
    context_blocks: torch.Tensor,
    context_valid_mask: torch.Tensor,
    weights: torch.Tensor,
    dimensions: int,
    error_bound: float,
    validity: torch.Tensor,
    *,
    store_encoding: bool,
    strict_unpred: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    error_bound = _positive_error_bound(error_bound)
    step = _cached_error_bound_step(blocks.device, error_bound)
    batch, levels, height, width = blocks.shape
    state = torch.zeros(
        (batch, levels + 1, height + 1, width + 1),
        device=blocks.device, dtype=blocks.dtype,
    )
    prediction = torch.zeros_like(blocks)
    if store_encoding:
        symbols = torch.zeros_like(blocks, dtype=torch.int64)
        unpred_mask = torch.zeros_like(blocks, dtype=torch.bool)
    else:
        symbols = torch.empty((1,), device=blocks.device, dtype=torch.int64)
        unpred_mask = torch.empty((1,), device=blocks.device, dtype=torch.bool)
    points = levels * height * width
    state_points = (levels + 1) * (height + 1) * (width + 1)
    _learned_lorenzo_encode_kernel[(batch,)](
        blocks, context_blocks, context_valid_mask, validity, weights, state,
        prediction, symbols, unpred_mask, step,
        LEVELS=levels, HEIGHT=height, WIDTH=width, POINTS=points,
        STATE_POINTS=state_points, BLOCK_SIZE=triton.next_power_of_2(points),
        DIMENSIONS=dimensions, STORE_ENCODING=store_encoding,
        STRICT_UNPRED=strict_unpred, num_warps=8,
    )
    return prediction, state[:, 1:, 1:, 1:], symbols, unpred_mask


@torch.no_grad()
def fused_learned_lorenzo_rollout(
    blocks: torch.Tensor,
    context_blocks: torch.Tensor,
    context_valid_mask: torch.Tensor,
    weights: torch.Tensor,
    dimensions: int,
    error_bound: float,
    *,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate detached closed-loop predictions and reconstructed blocks."""

    blocks, context_blocks, context_valid_mask, weights, validity = _validate_common(
        blocks, context_blocks, context_valid_mask, weights, dimensions, valid_mask,
    )
    prediction, reconstructed, _, _ = _launch_encode(
        blocks, context_blocks, context_valid_mask, weights, dimensions,
        error_bound, validity, store_encoding=False, strict_unpred=False,
    )
    return prediction, reconstructed


@torch.no_grad()
def fused_learned_lorenzo_encode(
    blocks: torch.Tensor,
    context_blocks: torch.Tensor,
    context_valid_mask: torch.Tensor,
    weights: torch.Tensor,
    dimensions: int,
    error_bound: float,
    *,
    valid_mask: torch.Tensor,
    radius: int | None = None,
    strict_unpred: bool = True,
) -> tuple[QuantizedResidual, torch.Tensor, torch.Tensor]:
    """Encode and reconstruct a batch of complete blocks."""

    if radius is not None and (isinstance(radius, bool) or not isinstance(radius, int) or radius < 0):
        raise ValueError("radius must be a non-negative integer or None")
    blocks, context_blocks, context_valid_mask, weights, validity = _validate_common(
        blocks, context_blocks, context_valid_mask, weights, dimensions, valid_mask,
    )
    prediction, reconstructed, symbols, unpred_mask = _launch_encode(
        blocks, context_blocks, context_valid_mask, weights, dimensions,
        error_bound, validity, store_encoding=True, strict_unpred=strict_unpred,
    )
    if not strict_unpred:
        unpred_mask.zero_()
    escape_mask = (
        torch.zeros_like(validity)
        if radius is None
        else validity & ~unpred_mask & ((symbols < -radius) | (symbols > radius))
    )
    stored = validity & ~unpred_mask & ~escape_mask
    zeros = torch.zeros_like(symbols)
    encoded = QuantizedResidual(
        symbols=torch.where(stored, symbols, zeros),
        escape_mask=escape_mask,
        escape_symbols=torch.where(escape_mask, symbols, zeros),
        valid_mask=validity,
        error_bound=float(error_bound), radius=radius, source_dtype=blocks.dtype,
        unpred_mask=unpred_mask,
        unpred_values=torch.where(unpred_mask, blocks, torch.zeros_like(blocks)),
    )
    return encoded, reconstructed, prediction


@torch.no_grad()
def fused_learned_lorenzo_decode(
    encoded: QuantizedResidual,
    context_blocks: torch.Tensor,
    context_valid_mask: torch.Tensor,
    weights: torch.Tensor,
    dimensions: int,
) -> torch.Tensor:
    """Decode a batch of blocks with the same learned causal stencil."""

    symbols = encoded.effective_symbols()
    blocks = torch.zeros_like(symbols, dtype=encoded.source_dtype)
    blocks, context_blocks, context_valid_mask, weights, validity = _validate_common(
        blocks, context_blocks, context_valid_mask, weights, dimensions,
        encoded.valid_mask,
    )
    symbols = symbols.to(device=blocks.device, dtype=torch.int64).contiguous()
    unpred_mask = encoded.unpred_mask.to(device=blocks.device, dtype=torch.bool).contiguous()
    unpred_values = encoded.unpred_values.to(device=blocks.device, dtype=blocks.dtype).contiguous()
    step = _cached_error_bound_step(blocks.device, encoded.error_bound)
    batch, levels, height, width = blocks.shape
    state = torch.zeros(
        (batch, levels + 1, height + 1, width + 1),
        device=blocks.device, dtype=blocks.dtype,
    )
    points = levels * height * width
    state_points = (levels + 1) * (height + 1) * (width + 1)
    _learned_lorenzo_decode_kernel[(batch,)](
        symbols, unpred_mask, unpred_values, context_blocks, context_valid_mask,
        validity, weights, state, step,
        LEVELS=levels, HEIGHT=height, WIDTH=width, POINTS=points,
        STATE_POINTS=state_points, BLOCK_SIZE=triton.next_power_of_2(points),
        DIMENSIONS=dimensions, num_warps=8,
    )
    return state[:, 1:, 1:, 1:]


__all__ = [
    "fused_learned_lorenzo_decode",
    "fused_learned_lorenzo_encode",
    "fused_learned_lorenzo_rollout",
]
