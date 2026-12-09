"""Deterministic error-bounded residual quantization for ECHO.

The normal symbol alphabet is ``[-radius, radius]`` when a finite radius is
configured.  Values outside that interval retain their complete signed integer
index.  Separately, a final floating-point reconstruction that exceeds the
strict bound is marked unpredictable and restored from its exact source bits.

PyTorch uses fixed-width integers, so this in-memory representation supports
all indices in signed int64 range.  The native container serializes strict raw
fallbacks in a dedicated Zstd side stream rather than polluting the Huffman
codebook with floating-point bit patterns.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any

import torch


_SIGNED_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}
_INT64_MAX = 2**63 - 1
UNPRED_SYMBOL = -(2**63)
DEFAULT_RECONSTRUCTION_ATOL = 0.0


def _coerce_error_bound(error_bound: float | torch.Tensor) -> float:
    if isinstance(error_bound, torch.Tensor):
        if error_bound.numel() != 1:
            raise ValueError("error_bound tensor must contain exactly one value")
        if error_bound.is_complex() or error_bound.dtype == torch.bool:
            raise TypeError("error_bound must be a real scalar")
        error_bound = error_bound.detach().item()
    elif isinstance(error_bound, bool) or not isinstance(error_bound, Real):
        raise TypeError("error_bound must be a real scalar")

    error_bound = float(error_bound)
    if not math.isfinite(error_bound) or error_bound <= 0:
        raise ValueError("error_bound must be finite and strictly positive")
    if not math.isfinite(2.0 * error_bound):
        raise ValueError("2 * error_bound must be finite")
    return error_bound


def _coerce_radius(radius: int | None) -> int | None:
    if radius is None:
        return None
    if isinstance(radius, bool) or not isinstance(radius, Integral):
        raise TypeError("radius must be a non-negative integer or None")
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius > _INT64_MAX:
        raise ValueError("radius cannot exceed the signed int64 range")
    return radius


def _require_real_floating_tensor(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.layout != torch.strided:
        raise TypeError(f"{name} must use strided tensor layout")
    if not value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} must have a real floating-point dtype")


def _binary_bool(value: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.layout != torch.strided:
        raise TypeError(f"{name} must use strided tensor layout")
    if value.is_complex():
        raise TypeError(f"{name} must have boolean or real numeric dtype")
    return value.to(dtype=torch.bool)


def _expand_valid_mask(
    valid_mask: torch.Tensor | None,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Expand supported spatial masks to exactly ``reference.shape``."""

    if valid_mask is None:
        return torch.ones_like(reference, dtype=torch.bool)

    mask = _binary_bool(valid_mask, "valid_mask")
    if mask.device != reference.device:
        raise ValueError("valid_mask and data tensor must be on the same device")

    if mask.shape == reference.shape:
        return mask
    if reference.ndim == 0:
        if mask.ndim == 0:
            return mask
        raise ValueError("valid_mask must be scalar for a scalar tensor")
    if mask.ndim == 0:
        return mask.expand(reference.shape)

    # Shared spatial mask: [H, W] -> [..., H, W].
    if (
        reference.ndim >= 2
        and mask.ndim == 2
        and mask.shape == reference.shape[-2:]
    ):
        prefix = (1,) * (reference.ndim - 2)
        return mask.reshape(*prefix, *mask.shape).expand(reference.shape)

    # Per-sample spatial mask: [B, H, W] -> [B, L, H, W].
    if (
        reference.ndim == 4
        and mask.ndim == 3
        and mask.shape[0] in (1, reference.shape[0])
        and mask.shape[-2:] == reference.shape[-2:]
    ):
        return mask[:, None, :, :].expand(reference.shape)

    raise ValueError(
        "valid_mask must be scalar, match the data shape, have shape [H, W], "
        "or have shape [B, H, W] for [B, L, H, W] data"
    )


def _coerce_reconstruction_atol(atol: float) -> float:
    if isinstance(atol, bool) or not isinstance(atol, Real):
        raise TypeError("atol must be a real scalar")
    value = float(atol)
    if not math.isfinite(value) or value < 0:
        raise ValueError("atol must be finite and non-negative")
    return value


@torch.no_grad()
def validate_reconstruction_error(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    error_bound: float | torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    atol: float = DEFAULT_RECONSTRUCTION_ATOL,
    label: str = "reconstruction",
) -> float:
    """Validate one reconstruction with the shared absolute-error criterion.

    The default is a strict comparison with no numerical allowance.  Encoding
    handles floating-point overshoots through raw-value fallback before this
    optional diagnostic is reached.
    """

    _require_real_floating_tensor(original, "original")
    _require_real_floating_tensor(reconstructed, "reconstructed")
    if original.shape != reconstructed.shape:
        raise ValueError("original and reconstructed must have the same shape")
    if original.device != reconstructed.device:
        raise ValueError("original and reconstructed must share a device")
    error_bound_value = _coerce_error_bound(error_bound)
    atol_value = _coerce_reconstruction_atol(atol)
    validity = _expand_valid_mask(valid_mask, original)
    if not validity.any().item():
        raise ValueError("valid_mask must contain at least one valid position")

    safe_original = torch.where(validity, original, torch.zeros_like(original))
    safe_reconstructed = torch.where(
        validity,
        reconstructed,
        torch.zeros_like(reconstructed),
    )
    if not torch.isfinite(safe_original).all().item():
        raise ValueError("original must be finite at every valid position")
    if not torch.isfinite(safe_reconstructed).all().item():
        raise ValueError("reconstructed must be finite at every valid position")

    errors = torch.where(
        validity,
        (original - reconstructed).abs(),
        torch.zeros_like(original),
    )
    max_error = float(errors.max().item())
    limit = error_bound_value + atol_value
    if max_error > limit:
        raise RuntimeError(
            f"{label} violated the configured error bound: "
            f"max_error={max_error:.17g} > "
            f"error_bound={error_bound_value:.17g} + atol={atol_value:.17g}"
        )
    return max_error


@dataclass(frozen=True, eq=False)
class QuantizedResidual:
    """In-memory quantized residual symbols and explicit escape side stream.

    Attributes
    ----------
    symbols:
        Signed int64 normal symbols.  Escape and invalid positions contain zero
        placeholders.
    escape_mask:
        Boolean marker tensor.  A ``True`` valid position reads its complete
        integer index from ``escape_symbols`` instead of ``symbols``.
    escape_symbols:
        Signed int64 escape side stream in dense tensor form; non-escape
        positions are zero.  A bitstream should serialize only entries selected
        by ``escape_mask``.
    valid_mask:
        Fully expanded boolean mask.  Invalid/padded positions are never codec
        symbols and all their stored placeholders are zero.
    error_bound:
        Absolute bound used to form these symbols.
    radius:
        Inclusive normal-symbol radius, or ``None`` for no finite-radius split.
    source_dtype:
        Floating dtype used for dequantized residual output.
    unpred_mask:
        Boolean marker for values whose final floating-point reconstruction did
        not satisfy the strict error bound.  These values bypass residual
        reconstruction and are restored directly from ``unpred_values``.
    unpred_values:
        Dense source-dtype storage for exact raw fallback values.  Only entries
        selected by ``unpred_mask`` are serialized.
    """

    symbols: torch.Tensor
    escape_mask: torch.Tensor
    escape_symbols: torch.Tensor
    valid_mask: torch.Tensor
    error_bound: float
    radius: int | None
    source_dtype: torch.dtype
    unpred_mask: torch.Tensor | None = None
    unpred_values: torch.Tensor | None = None

    def __post_init__(self) -> None:
        tensor_fields = {
            "symbols": self.symbols,
            "escape_mask": self.escape_mask,
            "escape_symbols": self.escape_symbols,
            "valid_mask": self.valid_mask,
        }
        for name, value in tensor_fields.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if value.layout != torch.strided:
                raise TypeError(f"{name} must use strided tensor layout")
        if self.symbols.dtype != torch.int64:
            raise TypeError("symbols must have dtype torch.int64")
        if self.escape_symbols.dtype != torch.int64:
            raise TypeError("escape_symbols must have dtype torch.int64")
        if self.escape_mask.dtype != torch.bool or self.valid_mask.dtype != torch.bool:
            raise TypeError("escape_mask and valid_mask must have dtype torch.bool")

        shape = self.symbols.shape
        device = self.symbols.device
        for name, value in tensor_fields.items():
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {tuple(shape)}")
            if value.device != device:
                raise ValueError("all QuantizedResidual tensors must share a device")

        expected_error_bound = _coerce_error_bound(self.error_bound)
        if expected_error_bound != self.error_bound:
            raise ValueError("error_bound must be stored as its canonical float value")
        radius = _coerce_radius(self.radius)
        if radius != self.radius:
            raise ValueError("radius must be stored as its canonical integer value")
        if not isinstance(self.source_dtype, torch.dtype):
            raise TypeError("source_dtype must be a torch.dtype")
        if not self.source_dtype.is_floating_point or self.source_dtype.is_complex:
            raise TypeError("source_dtype must be a real floating-point dtype")
        if (self.unpred_mask is None) != (self.unpred_values is None):
            raise ValueError("unpred_mask and unpred_values must both be present or absent")
        if self.unpred_mask is not None and self.unpred_values is not None:
            if self.unpred_mask.layout != torch.strided or self.unpred_values.layout != torch.strided:
                raise TypeError("unpred tensors must use strided tensor layout")
            if self.unpred_mask.dtype != torch.bool:
                raise TypeError("unpred_mask must have dtype torch.bool")
            if self.unpred_values.dtype != self.source_dtype:
                raise TypeError("unpred_values dtype must match source_dtype")
            if self.unpred_mask.shape != shape or self.unpred_values.shape != shape:
                raise ValueError("unpred tensors must match the symbol shape")
            if self.unpred_mask.device != device or self.unpred_values.device != device:
                raise ValueError("unpred tensors must share the symbol device")

    @property
    def shape(self) -> torch.Size:
        return self.symbols.shape

    @property
    def ndim(self) -> int:
        return self.symbols.ndim

    @property
    def device(self) -> torch.device:
        return self.symbols.device

    @property
    def dtype(self) -> torch.dtype:
        """The stored symbol dtype (always signed int64)."""

        return self.symbols.dtype

    @property
    def escape_count(self) -> int:
        return int(self.escape_mask.sum().item())

    @property
    def valid_count(self) -> int:
        return int(self.valid_mask.sum().item())

    @property
    def unpred_count(self) -> int:
        """Number of strict raw fallback values (diagnostics only)."""

        return 0 if self.unpred_mask is None else int(self.unpred_mask.sum().item())

    def effective_symbols(self) -> torch.Tensor:
        """Return signed indices, with zero at padding and raw fallbacks."""

        indices = torch.where(self.escape_mask, self.escape_symbols, self.symbols)
        if self.unpred_mask is not None:
            indices = torch.where(self.unpred_mask, torch.zeros_like(indices), indices)
        return indices

    @property
    def q(self) -> torch.Tensor:
        """Alias for :meth:`effective_symbols` useful in tests and diagnostics."""

        return self.effective_symbols()

    def to(self, device: torch.device | str) -> "QuantizedResidual":
        """Move all encoded tensors together while retaining codec metadata."""

        return QuantizedResidual(
            symbols=self.symbols.to(device=device),
            escape_mask=self.escape_mask.to(device=device),
            escape_symbols=self.escape_symbols.to(device=device),
            valid_mask=self.valid_mask.to(device=device),
            error_bound=self.error_bound,
            radius=self.radius,
            source_dtype=self.source_dtype,
            unpred_mask=(
                None if self.unpred_mask is None else self.unpred_mask.to(device=device)
            ),
            unpred_values=(
                None if self.unpred_values is None else self.unpred_values.to(device=device)
            ),
        )

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Let ``torch.equal(encoded, q_tensor)`` compare effective indices."""

        if func is torch.equal:
            kwargs = {} if kwargs is None else kwargs
            converted = tuple(
                arg.effective_symbols()
                if isinstance(arg, QuantizedResidual)
                else arg
                for arg in args
            )
            return torch.equal(*converted, **kwargs)
        return NotImplemented


@torch.no_grad()
def hard_quantize(
    residual: torch.Tensor,
    error_bound: float | torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    radius: int | None = None,
) -> QuantizedResidual:
    """Quantize a residual with deterministic nearest-step rounding.

    The step is exactly ``2 * error_bound`` and ties follow ``torch.round``
    (round-to-nearest, ties-to-even).  Invalid padding is replaced by zero
    before arithmetic, so arbitrary values there cannot enter symbol streams.
    """

    _require_real_floating_tensor(residual, "residual")
    error_bound_value = _coerce_error_bound(error_bound)
    radius_value = _coerce_radius(radius)
    expanded_valid_mask = _expand_valid_mask(valid_mask, residual)

    safe_residual = torch.where(
        expanded_valid_mask,
        residual,
        torch.zeros((), dtype=residual.dtype, device=residual.device),
    )
    # Float64 arithmetic makes the integer-index decision independent of a
    # low-precision model dtype.  Reconstruction is cast back to source_dtype.
    rounded = torch.round(safe_residual.to(torch.float64) / (2.0 * error_bound_value))
    indices = rounded.to(torch.int64)

    if radius_value is None:
        escape_mask = torch.zeros_like(expanded_valid_mask)
    else:
        escape_mask = expanded_valid_mask & (
            (indices < -radius_value) | (indices > radius_value)
        )

    zeros = torch.zeros_like(indices)
    symbols = torch.where(expanded_valid_mask & ~escape_mask, indices, zeros)
    escape_symbols = torch.where(escape_mask, indices, zeros)
    return QuantizedResidual(
        symbols=symbols,
        escape_mask=escape_mask,
        escape_symbols=escape_symbols,
        valid_mask=expanded_valid_mask,
        error_bound=error_bound_value,
        radius=radius_value,
        source_dtype=residual.dtype,
    )


@torch.no_grad()
def strict_unpred_fallback(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    encoded: QuantizedResidual,
    error_bound: float | torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[QuantizedResidual, torch.Tensor]:
    """Replace strict-bound failures with exact raw source values.

    The comparison is performed in float64 so a Python ``float`` error bound is
    not rounded outward to the source dtype.  This function contains no host
    synchronization: the dense mask/value tensors remain on the encoding device
    and are compacted only after the structured stream reaches CPU memory.
    """

    _require_real_floating_tensor(original, "original")
    _require_real_floating_tensor(reconstructed, "reconstructed")
    if original.shape != reconstructed.shape or encoded.shape != original.shape:
        raise ValueError("original, reconstructed, and encoded shapes must match")
    if original.device != reconstructed.device or encoded.device != original.device:
        raise ValueError("strict fallback tensors must share one device")
    error_bound_value = _coerce_error_bound(error_bound)
    validity = encoded.valid_mask
    if valid_mask is not None:
        validity = validity & _expand_valid_mask(valid_mask, original)
    errors = (original.to(torch.float64) - reconstructed.to(torch.float64)).abs()
    unpred_mask = validity & (
        ~torch.isfinite(original)
        | ~torch.isfinite(reconstructed)
        | (errors > error_bound_value)
        | (encoded.effective_symbols() == UNPRED_SYMBOL)
    )
    zeros = torch.zeros_like(encoded.symbols)
    strict_encoded = QuantizedResidual(
        symbols=torch.where(unpred_mask, zeros, encoded.symbols),
        escape_mask=encoded.escape_mask & ~unpred_mask,
        escape_symbols=torch.where(unpred_mask, zeros, encoded.escape_symbols),
        valid_mask=encoded.valid_mask,
        error_bound=encoded.error_bound,
        radius=encoded.radius,
        source_dtype=encoded.source_dtype,
        unpred_mask=unpred_mask,
        unpred_values=torch.where(
            unpred_mask,
            original.to(dtype=encoded.source_dtype),
            torch.zeros((), device=original.device, dtype=encoded.source_dtype),
        ),
    )
    strict_reconstruction = torch.where(
        unpred_mask,
        original,
        reconstructed,
    )
    return strict_encoded, strict_reconstruction


def _integer_symbols(q: torch.Tensor, name: str = "q") -> torch.Tensor:
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or QuantizedResidual")
    if q.layout != torch.strided:
        raise TypeError(f"{name} must use strided tensor layout")
    if q.dtype not in _SIGNED_INTEGER_DTYPES:
        raise TypeError(f"{name} must have a signed integer dtype")
    return q


def dequantize(
    q: QuantizedResidual | torch.Tensor,
    error_bound: float | torch.Tensor,
) -> torch.Tensor:
    """Recover the full dequantized residual tensor from encoded indices.

    Plain signed integer tensors are accepted for compatibility and yield the
    current default floating dtype.  :class:`QuantizedResidual` restores its
    recorded source dtype and verifies that the caller supplied the same bound.
    """

    error_bound_value = _coerce_error_bound(error_bound)
    if isinstance(q, QuantizedResidual):
        if error_bound_value != q.error_bound:
            raise ValueError(
                "error_bound does not match the QuantizedResidual metadata"
            )
        indices = q.effective_symbols()
        output_dtype = q.source_dtype
    else:
        indices = _integer_symbols(q)
        output_dtype = torch.get_default_dtype()

    return indices.to(dtype=output_dtype) * (2.0 * error_bound_value)


@torch.no_grad()
def reconstruct(
    pred: torch.Tensor,
    q: QuantizedResidual | torch.Tensor,
    error_bound: float | torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Add a dequantized residual to ``pred`` at valid positions.

    Invalid/padded output positions are deterministically zero.  When ``q`` is
    a :class:`QuantizedResidual`, an explicit ``valid_mask`` may narrow its
    stored mask but may not mark a previously unencoded position as valid.
    """

    _require_real_floating_tensor(pred, "pred")
    if isinstance(q, QuantizedResidual):
        if q.shape != pred.shape:
            raise ValueError("pred and QuantizedResidual shapes must match")
        if q.device != pred.device:
            raise ValueError("pred and QuantizedResidual must share a device")
        encoded_valid_mask = q.valid_mask
    else:
        indices = _integer_symbols(q)
        if indices.shape != pred.shape:
            raise ValueError("pred and q shapes must match")
        if indices.device != pred.device:
            raise ValueError("pred and q must share a device")
        encoded_valid_mask = torch.ones_like(pred, dtype=torch.bool)

    if valid_mask is None:
        requested_valid_mask = encoded_valid_mask
    else:
        requested_valid_mask = _expand_valid_mask(valid_mask, pred)
    effective_valid_mask = encoded_valid_mask & requested_valid_mask

    residual_hat = dequantize(q, error_bound).to(dtype=pred.dtype)
    reconstructed = pred + residual_hat
    if isinstance(q, QuantizedResidual):
        if q.unpred_mask is not None and q.unpred_values is not None:
            reconstructed = torch.where(
                q.unpred_mask,
                q.unpred_values.to(dtype=pred.dtype),
                reconstructed,
            )
    return torch.where(
        effective_valid_mask,
        reconstructed,
        torch.zeros((), dtype=pred.dtype, device=pred.device),
    )


__all__ = [
    "DEFAULT_RECONSTRUCTION_ATOL",
    "QuantizedResidual",
    "UNPRED_SYMBOL",
    "hard_quantize",
    "dequantize",
    "reconstruct",
    "strict_unpred_fallback",
    "validate_reconstruction_error",
]
