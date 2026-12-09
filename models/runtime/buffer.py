"""Causal reconstruction state for row-major and wavefront ECHO execution.

The buffer stores only values that an encoder and decoder can both reproduce.
It owns spatial boundary validity so callers cannot accidentally turn padded
right/bottom positions into causal context.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Iterator, Sequence

import torch


ROLES: tuple[str, str, str] = ("W", "N", "NW")


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _field_shape(shape: Sequence[int]) -> tuple[int, int, int]:
    if len(shape) != 3:
        raise ValueError("field shape must be [L, H, W]")
    levels, height, width = (
        _positive_int(value, name)
        for value, name in zip(shape, ("L", "H", "W"))
    )
    return levels, height, width


@dataclass(frozen=True)
class BlockExtent:
    """The real (unpadded) spatial extent of one block."""

    a: int
    b: int
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def valid_h(self) -> int:
        return self.y1 - self.y0

    @property
    def valid_w(self) -> int:
        return self.x1 - self.x0

    @property
    def valid_shape(self) -> tuple[int, int]:
        return self.valid_h, self.valid_w


def block_grid_shape(height: int, width: int, Hb: int, Wb: int) -> tuple[int, int]:
    """Return the number of block rows and columns."""

    height = _positive_int(height, "height")
    width = _positive_int(width, "width")
    Hb = _positive_int(Hb, "Hb")
    Wb = _positive_int(Wb, "Wb")
    return (height + Hb - 1) // Hb, (width + Wb - 1) // Wb


def iter_block_indices(height: int, width: int, Hb: int, Wb: int) -> Iterator[tuple[int, int]]:
    """Yield deterministic row-major block indices."""

    block_rows, block_cols = block_grid_shape(height, width, Hb, Wb)
    for a in range(block_rows):
        for b in range(block_cols):
            yield a, b


def iter_block_wavefronts(
    height: int,
    width: int,
    Hb: int,
    Wb: int,
) -> Iterator[tuple[tuple[int, int], ...]]:
    """Yield anti-diagonal block groups with no intra-group dependencies."""

    block_rows, block_cols = block_grid_shape(height, width, Hb, Wb)
    for diagonal in range(block_rows + block_cols - 1):
        positions = tuple(
            (a, diagonal - a)
            for a in range(block_rows)
            if 0 <= diagonal - a < block_cols
        )
        if positions:
            yield positions


def block_extent(
    height: int,
    width: int,
    Hb: int,
    Wb: int,
    a: int,
    b: int,
) -> BlockExtent:
    """Return the valid domain of block ``(a, b)`` and reject out-of-grid indices."""

    height = _positive_int(height, "height")
    width = _positive_int(width, "width")
    Hb = _positive_int(Hb, "Hb")
    Wb = _positive_int(Wb, "Wb")
    if isinstance(a, bool) or not isinstance(a, Integral):
        raise TypeError("a must be an integer")
    if isinstance(b, bool) or not isinstance(b, Integral):
        raise TypeError("b must be an integer")
    a, b = int(a), int(b)
    rows, cols = block_grid_shape(height, width, Hb, Wb)
    if not (0 <= a < rows and 0 <= b < cols):
        raise IndexError(f"block index {(a, b)} is outside grid {(rows, cols)}")
    y0, x0 = a * Hb, b * Wb
    return BlockExtent(a, b, y0, min(y0 + Hb, height), x0, min(x0 + Wb, width))


def extract_padded_block(
    field: torch.Tensor,
    a: int,
    b: int,
    Hb: int,
    Wb: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract ``[L, Hb, Wb]`` and its ``[Hb, Wb]`` spatial validity mask."""

    if not isinstance(field, torch.Tensor) or field.ndim != 3:
        raise ValueError("field must be a torch.Tensor with shape [L, H, W]")
    levels, height, width = _field_shape(field.shape)
    del levels
    extent = block_extent(height, width, Hb, Wb, a, b)
    padded = field.new_zeros((field.shape[0], int(Hb), int(Wb)))
    padded[:, : extent.valid_h, : extent.valid_w] = field[
        :, extent.y0 : extent.y1, extent.x0 : extent.x1
    ]
    valid_mask = torch.zeros((int(Hb), int(Wb)), dtype=torch.bool, device=field.device)
    valid_mask[: extent.valid_h, : extent.valid_w] = True
    return padded, valid_mask


def extract_padded_blocks(
    fields: torch.Tensor,
    a: int,
    b: int,
    Hb: int,
    Wb: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract one spatial block from every field in ``[B,L,H,W]``."""

    if not isinstance(fields, torch.Tensor) or fields.ndim != 4:
        raise ValueError("fields must be a torch.Tensor with shape [B,L,H,W]")
    batch_size, levels, height, width = fields.shape
    if min(batch_size, levels, height, width) <= 0:
        raise ValueError("B, L, H, and W must be positive")
    extent = block_extent(height, width, Hb, Wb, a, b)
    padded = fields.new_zeros((batch_size, levels, int(Hb), int(Wb)))
    padded[:, :, : extent.valid_h, : extent.valid_w] = fields[
        :, :, extent.y0 : extent.y1, extent.x0 : extent.x1
    ]
    valid_mask = torch.zeros((int(Hb), int(Wb)), dtype=torch.bool, device=fields.device)
    valid_mask[: extent.valid_h, : extent.valid_w] = True
    return padded, valid_mask


class ReconstructionBuffer:
    """Padded single-field buffer with strict row-major causal reads.

    Parameters
    ----------
    field_shape:
        Original unpadded ``[L, H, W]`` shape.
    Hb, Wb:
        Spatial block dimensions.

    Notes
    -----
    A per-level validity tensor is retained even though ordinary field boundaries
    have the same validity at every level.  This keeps the model-facing
    ``context_valid_mask`` interface able to represent future missing-level data.
    """

    def __init__(
        self,
        field_shape: Sequence[int],
        Hb: int,
        Wb: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.levels, self.height, self.width = _field_shape(field_shape)
        self.Hb = _positive_int(Hb, "Hb")
        self.Wb = _positive_int(Wb, "Wb")
        self.block_rows, self.block_cols = block_grid_shape(
            self.height, self.width, self.Hb, self.Wb
        )
        self.padded_height = self.block_rows * self.Hb
        self.padded_width = self.block_cols * self.Wb
        self.values = torch.zeros(
            (self.levels, self.padded_height, self.padded_width),
            device=device,
            dtype=dtype,
        )
        self.value_valid = torch.zeros_like(self.values, dtype=torch.bool)
        self._written: set[tuple[int, int]] = set()

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.levels, self.height, self.width

    def extent(self, a: int, b: int) -> BlockExtent:
        return block_extent(self.height, self.width, self.Hb, self.Wb, a, b)

    def iter_block_indices(self) -> Iterator[tuple[int, int]]:
        return iter_block_indices(self.height, self.width, self.Hb, self.Wb)

    def is_written(self, a: int, b: int) -> bool:
        self.extent(a, b)
        return (int(a), int(b)) in self._written

    def valid_mask(
        self,
        a: int,
        b: int,
        *,
        per_level: bool = False,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return geometric boundary validity for one block."""

        extent = self.extent(a, b)
        target_device = self.values.device if device is None else device
        mask = torch.zeros((self.Hb, self.Wb), dtype=torch.bool, device=target_device)
        mask[: extent.valid_h, : extent.valid_w] = True
        if per_level:
            mask = mask.unsqueeze(0).expand(self.levels, -1, -1).clone()
        return mask

    def write_block(
        self,
        a: int,
        b: int,
        block: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Write reconstructed values and their real-data validity.

        ``block`` may be padded ``[L,Hb,Wb]`` or cropped
        ``[L,valid_h,valid_w]``.  A two-dimensional mask is broadcast over
        levels; a three-dimensional mask can represent level-specific validity.
        """

        extent = self.extent(a, b)
        if self.is_written(a, b):
            raise RuntimeError(f"block {(a, b)} has already been written")
        if not isinstance(block, torch.Tensor) or block.ndim != 3:
            raise ValueError("block must have shape [L, Hb, Wb] or [L, valid_h, valid_w]")
        if block.shape[0] != self.levels:
            raise ValueError(f"expected L={self.levels}, got {block.shape[0]}")
        allowed_shapes = {
            (self.levels, self.Hb, self.Wb),
            (self.levels, extent.valid_h, extent.valid_w),
        }
        if tuple(block.shape) not in allowed_shapes:
            raise ValueError(
                f"block shape {tuple(block.shape)} is incompatible with padded/valid shapes "
                f"{sorted(allowed_shapes)}"
            )

        padded = self.values.new_zeros((self.levels, self.Hb, self.Wb))
        padded[:, : extent.valid_h, : extent.valid_w] = block[
            :, : extent.valid_h, : extent.valid_w
        ].to(device=self.values.device, dtype=self.values.dtype)
        geometric = self.valid_mask(a, b, per_level=True)
        if valid_mask is None:
            validity = geometric
        else:
            if not isinstance(valid_mask, torch.Tensor):
                raise TypeError("valid_mask must be a torch.Tensor")
            if valid_mask.ndim == 2:
                if tuple(valid_mask.shape) != (self.Hb, self.Wb):
                    raise ValueError("2-D valid_mask must have shape [Hb, Wb]")
                validity = valid_mask.to(device=self.values.device, dtype=torch.bool)[None].expand(
                    self.levels, -1, -1
                )
            elif valid_mask.ndim == 3:
                if tuple(valid_mask.shape) != (self.levels, self.Hb, self.Wb):
                    raise ValueError("3-D valid_mask must have shape [L, Hb, Wb]")
                validity = valid_mask.to(device=self.values.device, dtype=torch.bool)
            else:
                raise ValueError("valid_mask must have shape [Hb,Wb] or [L,Hb,Wb]")
            validity = validity & geometric

        y = slice(extent.y0, extent.y0 + self.Hb)
        x = slice(extent.x0, extent.x0 + self.Wb)
        destination = self.values[:, y, x]
        destination.copy_(torch.where(validity, padded, torch.zeros_like(padded)))
        self.value_valid[:, y, x].copy_(validity)
        self._written.add((extent.a, extent.b))

    def read_block(
        self,
        a: int,
        b: int,
        *,
        require_written: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return padded reconstructed values and per-level validity."""

        extent = self.extent(a, b)
        if require_written and not self.is_written(a, b):
            raise RuntimeError(f"block {(a, b)} has not been reconstructed yet")
        y = slice(extent.y0, extent.y0 + self.Hb)
        x = slice(extent.x0, extent.x0 + self.Wb)
        return self.values[:, y, x].clone(), self.value_valid[:, y, x].clone()

    def read_context(self, a: int, b: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read ``W/N/NW`` reconstructed context in fixed role order.

        Returns
        -------
        context_blocks:
            ``[3,L,Hb,Wb]``.
        availability:
            Integer ``[3]`` in role order ``[W,N,NW]``.
        context_valid_mask:
            Boolean ``[3,L,Hb,Wb]``.  Unavailable roles are all false.
        """

        self.extent(a, b)
        neighbours = ((a, b - 1), (a - 1, b), (a - 1, b - 1))
        availability_values = (b > 0, a > 0, a > 0 and b > 0)
        availability = torch.tensor(
            [int(value) for value in availability_values],
            dtype=torch.int64,
            device=self.values.device,
        )
        context = self.values.new_zeros((len(ROLES), self.levels, self.Hb, self.Wb))
        validity = torch.zeros_like(context, dtype=torch.bool)
        for role_index, (available, neighbour) in enumerate(
            zip(availability_values, neighbours)
        ):
            if available:
                block, block_validity = self.read_block(*neighbour, require_written=True)
                context[role_index] = block
                validity[role_index] = block_validity
        return context, availability, validity

    def reconstructed_field(self, *, clone: bool = True) -> torch.Tensor:
        """Return the original unpadded field domain."""

        result = self.values[:, : self.height, : self.width]
        return result.clone() if clone else result


class BatchedReconstructionBuffer:
    """One causal reconstruction state for a complete ``[B,L,H,W]`` batch."""

    def __init__(
        self,
        batch_size: int,
        field_shape: Sequence[int],
        Hb: int,
        Wb: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.batch_size = _positive_int(batch_size, "batch_size")
        self.levels, self.height, self.width = _field_shape(field_shape)
        self.Hb = _positive_int(Hb, "Hb")
        self.Wb = _positive_int(Wb, "Wb")
        self.block_rows, self.block_cols = block_grid_shape(
            self.height, self.width, self.Hb, self.Wb
        )
        self.padded_height = self.block_rows * self.Hb
        self.padded_width = self.block_cols * self.Wb
        self.values = torch.zeros(
            (
                self.batch_size,
                self.levels,
                self.padded_height,
                self.padded_width,
            ),
            device=device,
            dtype=dtype,
        )
        self.value_valid = torch.zeros_like(self.values, dtype=torch.bool)
        self._written: set[tuple[int, int]] = set()

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.levels, self.height, self.width

    def extent(self, a: int, b: int) -> BlockExtent:
        return block_extent(self.height, self.width, self.Hb, self.Wb, a, b)

    def iter_block_indices(self) -> Iterator[tuple[int, int]]:
        return iter_block_indices(self.height, self.width, self.Hb, self.Wb)

    def iter_wavefronts(self) -> Iterator[tuple[tuple[int, int], ...]]:
        return iter_block_wavefronts(
            self.height,
            self.width,
            self.Hb,
            self.Wb,
        )

    def read_contexts(
        self,
        positions: Sequence[tuple[int, int]],
        availability_by_position: torch.Tensor,
        context_validity_by_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return flattened ``[B*K,...]`` W/N/NW contexts for one wavefront."""

        positions = tuple(positions)
        count = len(positions)
        if count <= 0:
            raise ValueError("positions must be non-empty")
        if availability_by_position.shape != (count, len(ROLES)):
            raise ValueError("availability_by_position must have shape [K,3]")
        expected_validity = (count, len(ROLES), self.levels, self.Hb, self.Wb)
        if tuple(context_validity_by_position.shape) != expected_validity:
            raise ValueError(
                f"context_validity_by_position must have shape {expected_validity}"
            )
        context = self.values.new_zeros(
            (self.batch_size, count, len(ROLES), self.levels, self.Hb, self.Wb)
        )
        for position_index, (a, b) in enumerate(positions):
            self.extent(a, b)
            neighbours = ((a, b - 1), (a - 1, b), (a - 1, b - 1))
            available_values = (b > 0, a > 0, a > 0 and b > 0)
            for role_index, (available, neighbour) in enumerate(
                zip(available_values, neighbours)
            ):
                if not available:
                    continue
                if neighbour not in self._written:
                    raise RuntimeError(
                        f"context block {neighbour} was not reconstructed before {(a, b)}"
                    )
                extent = self.extent(*neighbour)
                y = slice(extent.y0, extent.y0 + self.Hb)
                x = slice(extent.x0, extent.x0 + self.Wb)
                context[:, position_index, role_index].copy_(self.values[:, :, y, x])
        availability = availability_by_position.to(
            device=self.values.device,
            dtype=torch.int64,
        )[None].expand(self.batch_size, -1, -1)
        validity = context_validity_by_position.to(
            device=self.values.device,
            dtype=torch.bool,
        )[None].expand(self.batch_size, -1, -1, -1, -1, -1)
        return (
            context.reshape(
                self.batch_size * count,
                len(ROLES),
                self.levels,
                self.Hb,
                self.Wb,
            ),
            availability.reshape(self.batch_size * count, len(ROLES)),
            validity.reshape(
                self.batch_size * count,
                len(ROLES),
                self.levels,
                self.Hb,
                self.Wb,
            ),
        )

    def write_blocks(
        self,
        positions: Sequence[tuple[int, int]],
        blocks: torch.Tensor,
        valid_masks: torch.Tensor,
    ) -> None:
        """Write reconstructed blocks shaped ``[B,K,L,Hb,Wb]``."""

        positions = tuple(positions)
        count = len(positions)
        expected = (
            self.batch_size,
            count,
            self.levels,
            self.Hb,
            self.Wb,
        )
        if tuple(blocks.shape) != expected:
            raise ValueError(f"blocks must have shape {expected}")
        if tuple(valid_masks.shape) != (count, self.Hb, self.Wb):
            raise ValueError("valid_masks must have shape [K,Hb,Wb]")
        for position_index, (a, b) in enumerate(positions):
            extent = self.extent(a, b)
            if (a, b) in self._written:
                raise RuntimeError(f"block {(a, b)} has already been written")
            y = slice(extent.y0, extent.y0 + self.Hb)
            x = slice(extent.x0, extent.x0 + self.Wb)
            validity = valid_masks[position_index].to(
                device=self.values.device,
                dtype=torch.bool,
            )[None, None].expand(self.batch_size, self.levels, -1, -1)
            self.values[:, :, y, x].copy_(
                torch.where(validity, blocks[:, position_index], 0)
            )
            self.value_valid[:, :, y, x].copy_(validity)
            self._written.add((a, b))

    def reconstructed_fields(self, *, clone: bool = True) -> torch.Tensor:
        result = self.values[:, :, : self.height, : self.width]
        return result.clone() if clone else result


__all__ = [
    "BlockExtent",
    "BatchedReconstructionBuffer",
    "ROLES",
    "ReconstructionBuffer",
    "block_extent",
    "block_grid_shape",
    "extract_padded_block",
    "extract_padded_blocks",
    "iter_block_indices",
    "iter_block_wavefronts",
]
