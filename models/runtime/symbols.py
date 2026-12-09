"""Compact field symbols with sparse raw fallbacks and lazy block views."""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
import math
import torch
from .quantizer import QuantizedResidual, UNPRED_SYMBOL


@dataclass(frozen=True)
class SymbolField:
    symbols: torch.Tensor
    unpred_indices: torch.Tensor
    unpred_values: torch.Tensor
    ready: object = None

    def __post_init__(self):
        if self.symbols.dtype != torch.int64 or self.symbols.ndim != 3:
            raise ValueError("field symbols must be int64 [L,H,W]")
        if not self.symbols.is_contiguous():
            raise ValueError("field symbols must be contiguous")
        if self.unpred_indices.dtype != torch.int64 or self.unpred_indices.ndim != 1:
            raise ValueError("raw fallback indices must be an int64 vector")
        if self.unpred_values.ndim != 1 or not self.unpred_values.is_floating_point():
            raise ValueError("raw fallback values must be a floating vector")
        if self.unpred_indices.numel() != self.unpred_values.numel():
            raise ValueError("raw fallback indices and values have different sizes")
        if any(
            (
                t.device != self.symbols.device
                for t in (self.unpred_indices, self.unpred_values)
            )
        ):
            raise ValueError("compact tensors must share a device")

    def to(self, device):
        """Wait for the producer stream before a CPU worker reads GPU symbols."""
        if self.ready is not None:
            self.ready.synchronize()
        return SymbolField(
            self.symbols.to(device),
            self.unpred_indices.to(device),
            self.unpred_values.to(device),
        )


class SymbolBlocks(Sequence):
    """Expose the legacy block interface without retaining dense block arrays."""

    def __init__(self, field, block_shape, error_bound, radius):
        self.field = field
        self.block_shape = tuple(block_shape)
        self.error_bound = error_bound
        self.radius = radius
        levels, height, width = field.symbols.shape
        self.rows = math.ceil(height / self.block_shape[0])
        self.cols = math.ceil(width / self.block_shape[1])
        positions = field.unpred_indices
        self.raw_levels = positions // (height * width)
        self.raw_rows = positions // width % height
        self.raw_cols = positions % width

    def __len__(self):
        return self.rows * self.cols

    def geometry(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        a, b = divmod(index, self.cols)
        _, height, width = self.field.symbols.shape
        hb, wb = self.block_shape
        return (a, b, min(hb, height - a * hb), min(wb, width - b * wb))

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple((self[i] for i in range(*index.indices(len(self)))))
        from .codec import EncodedBlock

        a, b, vh, vw = self.geometry(index)
        field = self.field
        levels, _, _ = field.symbols.shape
        hb, wb = self.block_shape
        y0, x0 = (a * hb, b * wb)
        q = field.symbols.new_zeros((levels, hb, wb))
        q[:, :vh, :vw] = field.symbols[:, y0 : y0 + vh, x0 : x0 + vw]
        valid = torch.zeros_like(q, dtype=torch.bool)
        valid[:, :vh, :vw] = True
        raw_mask = valid & (q == UNPRED_SYMBOL)
        raw_values = torch.zeros_like(q, dtype=field.unpred_values.dtype)
        selected = (
            (self.raw_rows >= y0)
            & (self.raw_rows < y0 + vh)
            & (self.raw_cols >= x0)
            & (self.raw_cols < x0 + vw)
        )
        raw_values[
            self.raw_levels[selected],
            self.raw_rows[selected] - y0,
            self.raw_cols[selected] - x0,
        ] = field.unpred_values[selected]
        q = torch.where(raw_mask, torch.zeros_like(q), q)
        escape = (
            torch.zeros_like(valid)
            if self.radius is None
            else valid & ~raw_mask & ((q < -self.radius) | (q > self.radius))
        )
        encoded = QuantizedResidual(
            symbols=torch.where(valid & ~escape, q, torch.zeros_like(q)),
            escape_mask=escape,
            escape_symbols=torch.where(escape, q, torch.zeros_like(q)),
            valid_mask=valid,
            error_bound=self.error_bound,
            radius=self.radius,
            source_dtype=field.unpred_values.dtype,
            unpred_mask=raw_mask,
            unpred_values=raw_values,
        )
        return EncodedBlock(a, b, vh, vw, "learned_lorenzo", encoded)
