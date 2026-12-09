"""Deterministic in-memory codec for the position-wise Lorenzo predictor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Iterable, Sequence

import torch
from torch import nn

from .buffer import BatchedReconstructionBuffer, ReconstructionBuffer, extract_padded_blocks
from .lorenzo_triton import (
    fused_learned_lorenzo_decode,
    fused_learned_lorenzo_encode,
    fused_learned_lorenzo_rollout,
)
from .profile import (
    DeterministicRuntimeProfile,
    RuntimeProfileMismatchError,
    generate_runtime_profile,
    validate_runtime_profile,
)
from .quantizer import QuantizedResidual, UNPRED_SYMBOL, validate_reconstruction_error
from .symbols import SymbolBlocks, SymbolField


def _validate_error_bound(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("error_bound must be a real scalar")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("error_bound must be finite and positive")
    return value


def _validate_radius(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError("radius must be a non-negative integer or None")
    return int(value)


def _model_device_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    anchor = next(model.parameters(), None)
    if anchor is None:
        anchor = next(model.buffers(), None)
    if anchor is None:
        raise ValueError("predictor must contain parameters or buffers")
    return anchor.device, anchor.dtype if anchor.is_floating_point() else torch.float32


def _model_geometry(model: nn.Module) -> tuple[int, int, int, int, int]:
    names = ("dimensions", "Hb", "Wb", "ph", "pw")
    if any(not hasattr(model, name) for name in names):
        raise ValueError("predictor is missing learned Lorenzo geometry")
    dimensions, Hb, Wb, ph, pw = (int(getattr(model, name)) for name in names)
    if dimensions not in (2, 3) or min(Hb, Wb, ph, pw) <= 0:
        raise ValueError("invalid learned Lorenzo geometry")
    if Hb % ph != 0 or Wb % pw != 0:
        raise ValueError("Hb/Wb must be divisible by ph/pw")
    return dimensions, Hb, Wb, ph, pw


def _model_weights(model: nn.Module) -> torch.Tensor:
    weights = getattr(model, "weights", None)
    if not isinstance(weights, torch.Tensor) or weights.ndim != 4:
        raise ValueError("predictor.weights must be a position-wise coefficient field")
    return weights


def _model_field_shape(model: nn.Module) -> tuple[int, int, int]:
    value = getattr(model, "field_shape", None)
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError("predictor.field_shape must be [L,H,W]")
    result = tuple(int(item) for item in value)
    if min(result) <= 0:
        raise ValueError("predictor.field_shape values must be positive")
    return result


def _expanded_model_weights(model: nn.Module) -> torch.Tensor:
    """Place learned interior stencils on their global target coordinates."""

    dimensions, _, _, _, _ = _model_geometry(model)
    levels, height, width = _model_field_shape(model)
    interior = _model_weights(model)
    terms = int(interior.shape[-1])
    expanded = interior.new_zeros((levels, height, width, terms))
    if dimensions == 2:
        expanded[:, 1:, 1:] = interior
    else:
        expanded[1:, 1:, 1:] = interior
    return expanded


def _weight_tile(
    expanded: torch.Tensor,
    buffer: BatchedReconstructionBuffer,
    a: int,
    b: int,
) -> torch.Tensor:
    """Gather one internal execution tile from the global weight field."""

    extent = buffer.extent(a, b)
    tile = expanded.new_zeros(
        (buffer.levels, buffer.Hb, buffer.Wb, expanded.shape[-1])
    )
    tile[:, : extent.valid_h, : extent.valid_w] = expanded[
        :, extent.y0 : extent.y1, extent.x0 : extent.x1
    ]
    return tile.contiguous()


def _canonical_vertical_coords(
    values: Sequence[float] | torch.Tensor | None,
    levels: int,
) -> torch.Tensor | None:
    if values is None:
        return None
    tensor = torch.as_tensor(values, dtype=torch.float64, device="cpu")
    if tuple(tensor.shape) not in ((levels,), (levels, 1)):
        raise ValueError("vertical_coords must have shape [L] or [L,1]")
    if not torch.isfinite(tensor).all():
        raise ValueError("vertical_coords must be finite")
    return tensor.clone()


def _block_context(
    buffer: BatchedReconstructionBuffer,
    a: int,
    b: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read W/N/NW values and exact boundary validity for one block."""

    device = buffer.values.device
    availability = torch.tensor(
        [[int(b > 0), int(a > 0), int(a > 0 and b > 0)]],
        device=device,
        dtype=torch.int64,
    )
    validity = torch.zeros(
        (1, 3, buffer.levels, buffer.Hb, buffer.Wb),
        device=device,
        dtype=torch.bool,
    )
    neighbours = ((a, b - 1), (a - 1, b), (a - 1, b - 1))
    for role, (na, nb) in enumerate(neighbours):
        if na < 0 or nb < 0:
            continue
        extent = buffer.extent(na, nb)
        validity[0, role, :, : extent.valid_h, : extent.valid_w] = True
    context, _, context_validity = buffer.read_contexts(
        ((a, b),), availability, validity
    )
    return context, context_validity


def _valid_mask(buffer: BatchedReconstructionBuffer, a: int, b: int) -> torch.Tensor:
    extent = buffer.extent(a, b)
    mask = torch.zeros(
        (buffer.Hb, buffer.Wb), device=buffer.values.device, dtype=torch.bool
    )
    mask[: extent.valid_h, : extent.valid_w] = True
    return mask


@torch.no_grad()
def rollout_reconstructed_fields(
    fields: torch.Tensor,
    predictor: nn.Module,
    error_bound: float,
) -> torch.Tensor:
    """Generate the exact detached closed-loop history used for training."""

    if not isinstance(fields, torch.Tensor) or fields.ndim != 4:
        raise ValueError("fields must have shape [B,L,H,W]")
    device, dtype = _model_device_dtype(predictor)
    if device.type != "cuda" or dtype != torch.float32:
        raise TypeError("learned Lorenzo rollout requires a CUDA float32 predictor")
    dimensions, Hb, Wb, _, _ = _model_geometry(predictor)
    field_shape = _model_field_shape(predictor)
    work = fields.detach().to(device=device, dtype=dtype)
    batch, levels, height, width = work.shape
    if (levels, height, width) != field_shape:
        raise ValueError("fields do not match the position-wise predictor grid")
    if (dimensions == 2 and levels != 1) or (dimensions == 3 and levels < 2):
        raise ValueError("field dimensionality does not match predictor.dimensions")
    buffer = BatchedReconstructionBuffer(
        batch, (levels, height, width), Hb, Wb, device=device, dtype=dtype
    )
    weights = _expanded_model_weights(predictor).detach()
    for a, b in buffer.iter_block_indices():
        target, valid_mask = extract_padded_blocks(work, a, b, Hb, Wb)
        context, context_validity = _block_context(buffer, a, b)
        _, reconstructed = fused_learned_lorenzo_rollout(
            target, context, context_validity,
            _weight_tile(weights, buffer, a, b), dimensions,
            error_bound, valid_mask=valid_mask,
        )
        buffer.write_blocks(((a, b),), reconstructed[:, None], valid_mask[None])
    return buffer.reconstructed_fields().detach()


@dataclass(frozen=True)
class EncodedBlock:
    """One row-major block of learned Lorenzo residual symbols."""

    a: int
    b: int
    valid_h: int
    valid_w: int
    mode: str
    quantized: QuantizedResidual

    def __post_init__(self) -> None:
        if min(self.valid_h, self.valid_w) <= 0:
            raise ValueError("encoded block valid sizes must be positive")
        if self.mode != "learned_lorenzo":
            raise ValueError("encoded block mode must be 'learned_lorenzo'")
        if not isinstance(self.quantized, QuantizedResidual):
            raise TypeError("quantized must be a QuantizedResidual")

    @property
    def block_index(self) -> tuple[int, int]:
        return self.a, self.b

    @property
    def valid_shape(self) -> tuple[int, int]:
        return self.valid_h, self.valid_w

    @property
    def symbols(self) -> torch.Tensor:
        return self.quantized.symbols


@dataclass(frozen=True)
class StructuredBitstream:
    """In-memory representation consumed by the field-global C++ coder."""

    field_shape: tuple[int, int, int]
    block_shape: tuple[int, int]
    patch_shape: tuple[int, int]
    error_bound: float
    radius: int | None
    profile_id: str
    blocks: Sequence[EncodedBlock]
    runtime_profile: DeterministicRuntimeProfile | None = None
    vertical_coords: torch.Tensor | None = None
    compact: SymbolField | None = None

    def __post_init__(self) -> None:
        if len(self.field_shape) != 3 or min(self.field_shape) <= 0:
            raise ValueError("field_shape must be positive [L,H,W]")
        if len(self.block_shape) != 2 or min(self.block_shape) <= 0:
            raise ValueError("block_shape must be positive [Hb,Wb]")
        if len(self.patch_shape) != 2 or min(self.patch_shape) <= 0:
            raise ValueError("patch_shape must be positive [ph,pw]")
        _validate_error_bound(self.error_bound)
        _validate_radius(self.radius)
        if not self.profile_id:
            raise ValueError("profile_id must be non-empty")
        if (
            self.compact is not None
            and tuple(self.compact.symbols.shape) != self.field_shape
        ):
            raise ValueError("compact symbols do not match field_shape")
        if self.runtime_profile is not None:
            validate_runtime_profile(self.profile_id, self.runtime_profile)
        if self.vertical_coords is not None:
            if self.vertical_coords.device.type != "cpu":
                raise ValueError("vertical_coords must be stored on CPU")
            if tuple(self.vertical_coords.shape) not in (
                (self.field_shape[0],), (self.field_shape[0], 1)
            ):
                raise ValueError("vertical_coords must have shape [L] or [L,1]")

    @property
    def Hb(self) -> int:
        return self.block_shape[0]

    @property
    def Wb(self) -> int:
        return self.block_shape[1]

    @property
    def ph(self) -> int:
        return self.patch_shape[0]

    @property
    def pw(self) -> int:
        return self.patch_shape[1]

    @property
    def unpred_count(self) -> int:
        if self.compact is not None:
            return self.compact.unpred_values.numel()
        return sum(block.quantized.unpred_count for block in self.blocks)

    @property
    def unpred_ratio(self) -> float:
        return self.unpred_count / math.prod(self.field_shape)


def _quantized_sample(encoded: QuantizedResidual, index: int) -> QuantizedResidual:
    return QuantizedResidual(
        symbols=encoded.symbols[index],
        escape_mask=encoded.escape_mask[index],
        escape_symbols=encoded.escape_symbols[index],
        valid_mask=encoded.valid_mask[index],
        error_bound=encoded.error_bound,
        radius=encoded.radius,
        source_dtype=encoded.source_dtype,
        unpred_mask=encoded.unpred_mask[index],
        unpred_values=encoded.unpred_values[index],
    )


def _stack_quantized(samples: Sequence[QuantizedResidual], device: torch.device) -> QuantizedResidual:
    values = tuple(samples)
    if not values:
        raise ValueError("quantized samples must be non-empty")
    first = values[0]
    return QuantizedResidual(
        symbols=torch.stack([item.symbols for item in values]).to(device),
        escape_mask=torch.stack([item.escape_mask for item in values]).to(device),
        escape_symbols=torch.stack([item.escape_symbols for item in values]).to(device),
        valid_mask=torch.stack([item.valid_mask for item in values]).to(device),
        error_bound=first.error_bound,
        radius=first.radius,
        source_dtype=first.source_dtype,
        unpred_mask=torch.stack([item.unpred_mask for item in values]).to(device),
        unpred_values=torch.stack([item.unpred_values for item in values]).to(device),
    )


def _runtime_profile(predictor: nn.Module) -> DeterministicRuntimeProfile:
    return generate_runtime_profile(
        predictor,
        normalization_metadata={"codec": "shared_learned_lorenzo"},
        execution_mode="eager",
    )


@torch.no_grad()
def encode_fields(
    fields: torch.Tensor,
    predictor: nn.Module,
    error_bound: float,
    *,
    radius: int | None = None,
    vertical_coords: Sequence[float] | torch.Tensor | None = None,
    verify_reconstruction: bool = False,
    compact: bool = True,
) -> tuple[tuple[StructuredBitstream, ...], torch.Tensor]:
    """Encode timestamps independently while executing them in one GPU batch."""

    if not isinstance(fields, torch.Tensor) or fields.ndim != 4:
        raise ValueError("fields must have shape [B,L,H,W]")
    error_bound = _validate_error_bound(error_bound)
    radius = _validate_radius(radius)
    device, dtype = _model_device_dtype(predictor)
    if device.type != "cuda" or dtype != torch.float32:
        raise TypeError("learned Lorenzo encoding requires CUDA float32")
    dimensions, Hb, Wb, ph, pw = _model_geometry(predictor)
    model_field_shape = _model_field_shape(predictor)
    work = fields.detach().to(device=device, dtype=dtype)
    batch, levels, height, width = work.shape
    if (levels, height, width) != model_field_shape:
        raise ValueError("fields do not match the position-wise predictor grid")
    encoded_vertical = _canonical_vertical_coords(vertical_coords, levels)
    profile = _runtime_profile(predictor)
    buffer = BatchedReconstructionBuffer(
        batch, (levels, height, width), Hb, Wb, device=device, dtype=dtype
    )
    payloads: list[list[EncodedBlock]] = [[] for _ in range(batch)]
    symbols = torch.empty_like(work, dtype=torch.int64) if compact else None
    weights = _expanded_model_weights(predictor).detach()
    for a, b in buffer.iter_block_indices():
        target, valid_mask = extract_padded_blocks(work, a, b, Hb, Wb)
        context, context_validity = _block_context(buffer, a, b)
        encoded, reconstructed, _ = fused_learned_lorenzo_encode(
            target, context, context_validity,
            _weight_tile(weights, buffer, a, b), dimensions,
            error_bound, valid_mask=valid_mask,
            radius=radius, strict_unpred=True,
        )
        if verify_reconstruction:
            validate_reconstruction_error(
                target, reconstructed, error_bound, valid_mask=valid_mask,
                atol=0.0, label=f"learned Lorenzo block {(a, b)} reconstruction",
            )
        buffer.write_blocks(((a, b),), reconstructed[:, None], valid_mask[None])
        extent = buffer.extent(a, b)
        if compact:
            effective = torch.where(
                encoded.unpred_mask, UNPRED_SYMBOL, encoded.effective_symbols()
            )
            symbols[:, :, extent.y0 : extent.y1, extent.x0 : extent.x1] = effective[
                :, :, : extent.valid_h, : extent.valid_w
            ]
        else:
            encoded_cpu = encoded.to("cpu")
            for sample in range(batch):
                payloads[sample].append(
                    EncodedBlock(
                        a=a,
                        b=b,
                        valid_h=extent.valid_h,
                        valid_w=extent.valid_w,
                        mode="learned_lorenzo",
                        quantized=_quantized_sample(encoded_cpu, sample),
                    )
                )
    compact_fields = []
    if compact:
        for sample in range(batch):
            indices = (symbols[sample].reshape(-1) == UNPRED_SYMBOL).nonzero().flatten()
            compact_fields.append(
                SymbolField(
                    symbols[sample],
                    indices,
                    work[sample].reshape(-1)[indices],
                )
            )
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(device))
        compact_fields = [
            SymbolField(f.symbols, f.unpred_indices, f.unpred_values, ready)
            for f in compact_fields
        ]
    streams = tuple(
        StructuredBitstream(
            field_shape=(levels, height, width),
            block_shape=(Hb, Wb),
            patch_shape=(ph, pw),
            error_bound=error_bound,
            radius=radius,
            profile_id=profile.profile_id,
            runtime_profile=profile,
            vertical_coords=encoded_vertical,
            blocks=(
                SymbolBlocks(compact_fields[sample], (Hb, Wb), error_bound, radius)
                if compact
                else tuple(payloads[sample])
            ),
            compact=compact_fields[sample] if compact else None,
        )
        for sample in range(batch)
    )
    return streams, buffer.reconstructed_fields().to(fields.device, fields.dtype)


@torch.no_grad()
def encode_field(
    field: torch.Tensor,
    predictor: nn.Module,
    error_bound: float,
    **kwargs: object,
) -> tuple[StructuredBitstream, torch.Tensor]:
    if not isinstance(field, torch.Tensor) or field.ndim != 3:
        raise ValueError("field must have shape [L,H,W]")
    streams, reconstruction = encode_fields(field.unsqueeze(0), predictor, error_bound, **kwargs)
    return streams[0], reconstruction[0]


@torch.no_grad()
def decode_fields(
    bitstreams: Iterable[StructuredBitstream],
    predictor: nn.Module,
) -> torch.Tensor:
    """Decode same-geometry timestamp streams in parallel on the GPU."""

    device, dtype = _model_device_dtype(predictor)
    # Consume bounded CPU decoder results immediately. Only the compact GPU
    # fields survive until the batched reconstruction starts.
    streams = []
    source = iter(bitstreams)
    try:
        for stream in source:
            if not isinstance(stream, StructuredBitstream):
                raise TypeError("every bitstream must be a StructuredBitstream")
            if stream.compact is not None:
                field = stream.compact.to(device)
                stream = StructuredBitstream(
                    field_shape=stream.field_shape,
                    block_shape=stream.block_shape,
                    patch_shape=stream.patch_shape,
                    error_bound=stream.error_bound,
                    radius=stream.radius,
                    profile_id=stream.profile_id,
                    blocks=SymbolBlocks(
                        field, stream.block_shape, stream.error_bound, stream.radius
                    ),
                    runtime_profile=stream.runtime_profile,
                    vertical_coords=stream.vertical_coords,
                    compact=field,
                )
            streams.append(stream)
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()
    if not streams:
        raise ValueError("bitstreams must be non-empty")
    first = streams[0]
    if not all(isinstance(stream, StructuredBitstream) for stream in streams):
        raise TypeError("every bitstream must be a StructuredBitstream")
    profile = _runtime_profile(predictor)
    for stream in streams:
        validate_runtime_profile(stream.runtime_profile or stream.profile_id, profile)
        if (
            stream.field_shape != first.field_shape
            or stream.block_shape != first.block_shape
            or stream.patch_shape != first.patch_shape
            or stream.error_bound != first.error_bound
            or stream.radius != first.radius
        ):
            raise ValueError("batched streams must share geometry and quantizer metadata")
    dimensions, Hb, Wb, ph, pw = _model_geometry(predictor)
    model_field_shape = _model_field_shape(predictor)
    if (Hb, Wb, ph, pw) != (*first.block_shape, *first.patch_shape):
        raise RuntimeProfileMismatchError("bitstream geometry does not match predictor")
    device, dtype = _model_device_dtype(predictor)
    levels, height, width = first.field_shape
    if first.field_shape != model_field_shape:
        raise RuntimeProfileMismatchError("bitstream field shape does not match predictor")
    batch = len(streams)
    buffer = BatchedReconstructionBuffer(
        batch, first.field_shape, Hb, Wb, device=device, dtype=dtype
    )
    weights = _expanded_model_weights(predictor).detach()
    expected_blocks = len(tuple(buffer.iter_block_indices()))
    if any(len(stream.blocks) != expected_blocks for stream in streams):
        raise ValueError("bitstream block count does not match field geometry")
    for block_index, (a, b) in enumerate(buffer.iter_block_indices()):
        selected = tuple(stream.blocks[block_index] for stream in streams)
        if any(block.block_index != (a, b) or block.mode != "learned_lorenzo" for block in selected):
            raise ValueError("bitstream blocks are not learned Lorenzo row-major blocks")
        encoded = _stack_quantized(tuple(block.quantized for block in selected), device)
        context, context_validity = _block_context(buffer, a, b)
        reconstructed = fused_learned_lorenzo_decode(
            encoded, context, context_validity,
            _weight_tile(weights, buffer, a, b), dimensions,
        )
        valid_mask = _valid_mask(buffer, a, b)
        buffer.write_blocks(((a, b),), reconstructed[:, None], valid_mask[None])
    return buffer.reconstructed_fields()


@torch.no_grad()
def decode_field(
    bitstream: StructuredBitstream,
    predictor: nn.Module,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    **_: object,
) -> torch.Tensor:
    model_device, _ = _model_device_dtype(predictor)
    if device is not None and torch.device(device) != model_device:
        raise RuntimeProfileMismatchError("decoder device must match predictor device")
    result = decode_fields((bitstream,), predictor)[0]
    if dtype is not None:
        result = result.to(dtype=dtype)
    return result


__all__ = [
    "EncodedBlock",
    "StructuredBitstream",
    "decode_field",
    "decode_fields",
    "encode_field",
    "encode_fields",
    "rollout_reconstructed_fields",
]
