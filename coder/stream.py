"""ECHO stream bridge for native Huffman symbols and Zstd raw fallbacks."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
import time
from typing import Any

import torch

from models.runtime.codec import StructuredBitstream
from models.runtime.profile import DeterministicRuntimeProfile
from models.runtime.quantizer import UNPRED_SYMBOL
from models.runtime.symbols import SymbolBlocks, SymbolField
from utils.cpu_memory import bounded_map, workspace_workers
from utils.memory_guard import start_memory_guard

from .backend import CppHuffmanZstdEncoder, EntropyCodingStats, decompress_native


_DTYPE_TO_NAME = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
}
_NAME_TO_DTYPE = {name: dtype for dtype, name in _DTYPE_TO_NAME.items()}


def _metadata_for_stream(
    bitstream: StructuredBitstream,
    source_dtype: torch.dtype,
    unpred_count: int,
    unpred_raw_bytes: int,
) -> bytes:
    if source_dtype not in _DTYPE_TO_NAME:
        raise TypeError(f"unsupported source dtype for coder container: {source_dtype}")
    metadata = {
        "field_shape": list(bitstream.field_shape),
        "block_shape": list(bitstream.block_shape),
        "patch_shape": list(bitstream.patch_shape),
        "error_bound": bitstream.error_bound,
        "radius": bitstream.radius,
        "profile_id": bitstream.profile_id,
        "runtime_profile": (
            asdict(bitstream.runtime_profile)
            if bitstream.runtime_profile is not None
            else None
        ),
        "vertical_coords": (
            {
                "shape": list(bitstream.vertical_coords.shape),
                "values": bitstream.vertical_coords.reshape(-1).tolist(),
            }
            if bitstream.vertical_coords is not None
            else None
        ),
        "source_dtype": _DTYPE_TO_NAME[source_dtype],
        "entropy_backend": "cpp_huffman_zstd",
        "entropy_grouping": "field_global",
        "symbol_scan": "level_y_x_field_row_major",
        "unpred_encoding": "int64_min_sentinel_plus_zstd_raw_bits",
        "unpred_count": unpred_count,
        "unpred_raw_bytes": unpred_raw_bytes,
        "blocks": [
            {
                "a": a,
                "b": b,
                "valid_h": min(
                    bitstream.Hb, bitstream.field_shape[1] - a * bitstream.Hb
                ),
                "valid_w": min(
                    bitstream.Wb, bitstream.field_shape[2] - b * bitstream.Wb
                ),
                "mode": "learned_lorenzo",
            }
            for a in range(math.ceil(bitstream.field_shape[1] / bitstream.Hb))
            for b in range(math.ceil(bitstream.field_shape[2] / bitstream.Wb))
        ],
    }
    return json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _integer_tuple(value: object, length: int, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must contain {length} integers")
    result = tuple(int(item) for item in value)
    if any(item <= 0 for item in result):
        raise ValueError(f"{name} values must be positive")
    return result


def _rebuild_bitstream(
    metadata: dict[str, Any],
    symbols: torch.Tensor,
    unpred_bytes: torch.Tensor,
) -> StructuredBitstream:
    if metadata.get("entropy_backend") != "cpp_huffman_zstd":
        raise ValueError("container was not produced by the C++ Huffman+Zstd backend")
    if metadata.get("entropy_grouping") != "field_global":
        raise ValueError("unsupported entropy grouping")
    if metadata.get("symbol_scan") != "level_y_x_field_row_major":
        raise ValueError("unsupported symbol scan order")
    if metadata.get("unpred_encoding") != "int64_min_sentinel_plus_zstd_raw_bits":
        raise ValueError("unsupported unpred side-stream encoding")
    if symbols.dtype != torch.int64 or symbols.ndim != 1 or symbols.device.type != "cpu":
        raise TypeError("native decoder symbols must be a CPU int64 vector")

    field_shape = _integer_tuple(metadata.get("field_shape"), 3, "field_shape")
    block_shape = _integer_tuple(metadata.get("block_shape"), 2, "block_shape")
    patch_shape = _integer_tuple(metadata.get("patch_shape"), 2, "patch_shape")
    levels, height, width = field_shape
    Hb, Wb = block_shape
    expected_rows = (height + Hb - 1) // Hb
    expected_cols = (width + Wb - 1) // Wb
    block_metadata = metadata.get("blocks")
    if not isinstance(block_metadata, list) or len(block_metadata) != expected_rows * expected_cols:
        raise ValueError("block metadata count does not match field geometry")
    expected_symbol_count = levels * height * width
    if symbols.numel() != expected_symbol_count:
        raise ValueError("native field residual has an invalid symbol count")
    field_residual = symbols.reshape(levels, height, width)

    dtype_name = metadata.get("source_dtype")
    if dtype_name not in _NAME_TO_DTYPE:
        raise ValueError(f"unsupported source dtype in coder metadata: {dtype_name!r}")
    source_dtype = _NAME_TO_DTYPE[dtype_name]
    expected_unpred_count = int(metadata.get("unpred_count", -1))
    expected_unpred_bytes = int(metadata.get("unpred_raw_bytes", -1))
    if expected_unpred_count < 0 or expected_unpred_bytes < 0:
        raise ValueError("invalid unpred metadata counts")
    field_unpred_mask = field_residual == UNPRED_SYMBOL
    actual_unpred_count = int(field_unpred_mask.sum().item())
    value_bytes = torch.empty((), dtype=source_dtype).element_size()
    if (
        actual_unpred_count != expected_unpred_count
        or expected_unpred_bytes != expected_unpred_count * value_bytes
        or unpred_bytes.numel() != expected_unpred_bytes
    ):
        raise ValueError("unpred mask and raw side-stream counts do not match")
    indices = field_unpred_mask.reshape(-1).nonzero().flatten()
    del field_unpred_mask
    compact = SymbolField(field_residual, indices, unpred_bytes.view(source_dtype))
    for linear_index, raw_block in enumerate(block_metadata):
        expected_a, expected_b = divmod(linear_index, expected_cols)
        expected_h = min(Hb, height - expected_a * Hb)
        expected_w = min(Wb, width - expected_b * Wb)
        if not isinstance(raw_block, dict) or (
            raw_block.get("a"),
            raw_block.get("b"),
            raw_block.get("valid_h"),
            raw_block.get("valid_w"),
            raw_block.get("mode"),
        ) != (expected_a, expected_b, expected_h, expected_w, "learned_lorenzo"):
            raise ValueError("block metadata is not deterministic row-major geometry")
    error_bound = float(metadata["error_bound"])
    radius_value = metadata.get("radius")
    radius = None if radius_value is None else int(radius_value)
    raw_profile = metadata.get("runtime_profile")
    if raw_profile is not None and not isinstance(raw_profile, dict):
        raise ValueError("runtime_profile must be an object or null")
    runtime_profile = (
        None if raw_profile is None else DeterministicRuntimeProfile(**raw_profile)
    )
    raw_vertical = metadata.get("vertical_coords")
    if raw_vertical is None:
        vertical_coords = None
    else:
        if not isinstance(raw_vertical, dict):
            raise ValueError("vertical_coords must be an object or null")
        raw_shape = raw_vertical.get("shape")
        if not isinstance(raw_shape, list) or len(raw_shape) not in (1, 2):
            raise ValueError("invalid vertical_coords shape metadata")
        shape = _integer_tuple(raw_shape, len(raw_shape), "vertical_coords.shape")
        if shape not in ((levels,), (levels, 1)):
            raise ValueError("vertical_coords shape does not match field levels")
        values = raw_vertical.get("values")
        if not isinstance(values, list) or len(values) != levels:
            raise ValueError("vertical_coords values do not match field levels")
        vertical_coords = torch.tensor(values, dtype=torch.float64).reshape(shape)

    return StructuredBitstream(
        field_shape=field_shape,
        block_shape=block_shape,
        patch_shape=patch_shape,
        error_bound=error_bound,
        radius=radius,
        profile_id=str(metadata["profile_id"]),
        blocks=SymbolBlocks(compact, block_shape, error_bound, radius),
        runtime_profile=runtime_profile,
        vertical_coords=vertical_coords,
        compact=compact,
    )


def _field_quantized_payload(
    bitstream: StructuredBitstream,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Materialize Huffman symbols and exact raw fallback bytes on CPU."""

    if bitstream.compact is not None:
        field = bitstream.compact.to("cpu")
        return (
            field.symbols,
            field.unpred_values.contiguous().view(torch.uint8),
            field.unpred_values.numel(),
        )
    levels, height, width = bitstream.field_shape
    Hb, Wb = bitstream.block_shape
    expected_rows = (height + Hb - 1) // Hb
    expected_cols = (width + Wb - 1) // Wb
    if len(bitstream.blocks) != expected_rows * expected_cols:
        raise ValueError("structured block count does not match field geometry")

    residual = torch.empty((levels, height, width), dtype=torch.int64)
    source_dtype = bitstream.blocks[0].quantized.source_dtype
    field_unpred_mask = torch.zeros((levels, height, width), dtype=torch.bool)
    field_unpred_values = torch.zeros(
        (levels, height, width),
        dtype=source_dtype,
    )
    for linear_index, block in enumerate(bitstream.blocks):
        expected_a, expected_b = divmod(linear_index, expected_cols)
        expected_h = min(Hb, height - expected_a * Hb)
        expected_w = min(Wb, width - expected_b * Wb)
        if (block.a, block.b) != (expected_a, expected_b) or block.valid_shape != (
            expected_h,
            expected_w,
        ):
            raise ValueError("structured blocks are not deterministic row-major geometry")
        if block.quantized.source_dtype != source_dtype:
            raise ValueError("all residual blocks must use the same source dtype")
        effective = block.quantized.effective_symbols()
        block_unpred_mask = block.quantized.unpred_mask
        block_unpred_values = block.quantized.unpred_values
        assert block_unpred_mask is not None
        assert block_unpred_values is not None
        target = residual[
            :,
            block.a * Hb : block.a * Hb + block.valid_h,
            block.b * Wb : block.b * Wb + block.valid_w,
        ]
        source_unpred = block_unpred_mask[:, : block.valid_h, : block.valid_w]
        target.copy_(
            torch.where(
                source_unpred,
                torch.full_like(target, UNPRED_SYMBOL),
                effective[:, : block.valid_h, : block.valid_w],
            )
        )
        field_unpred_mask[
            :,
            block.a * Hb : block.a * Hb + block.valid_h,
            block.b * Wb : block.b * Wb + block.valid_w,
        ] = source_unpred
        field_unpred_values[
            :,
            block.a * Hb : block.a * Hb + block.valid_h,
            block.b * Wb : block.b * Wb + block.valid_w,
        ] = block_unpred_values[:, : block.valid_h, : block.valid_w]
    raw_values = field_unpred_values[field_unpred_mask].contiguous()
    raw_bytes = raw_values.view(torch.uint8)
    return residual.contiguous(), raw_bytes, raw_values.numel()


def compress_structured_bitstream(
    bitstream: StructuredBitstream,
    *,
    zstd_level: int = 3,
) -> tuple[bytes, EntropyCodingStats]:
    """Compress one complete field residual with one global Huffman/Zstd frame."""

    start_memory_guard()
    workspace_workers(1, 1, math.prod(bitstream.field_shape))
    residual, unpred_bytes, unpred_count = _field_quantized_payload(bitstream)
    source_dtype = (
        bitstream.compact.unpred_values.dtype
        if bitstream.compact is not None
        else bitstream.blocks[0].quantized.source_dtype
    )
    metadata = _metadata_for_stream(
        bitstream,
        source_dtype,
        unpred_count,
        unpred_bytes.numel(),
    )
    with CppHuffmanZstdEncoder(zstd_level=zstd_level) as encoder:
        encoder.add_symbols(residual.reshape(-1))
        encoder.add_unpred_bytes(unpred_bytes)
        return encoder.finish(metadata)


def compress_structured_bitstreams(
    bitstreams: tuple[StructuredBitstream, ...] | list[StructuredBitstream],
    *,
    zstd_level: int = 3,
    max_workers: int | None = None,
) -> tuple[tuple[bytes, ...], tuple[EntropyCodingStats, ...]]:
    """Compress independent fields with bounded CPU materialization and scratch."""
    streams = tuple(bitstreams)
    if not streams:
        raise ValueError("bitstreams must contain at least one field")
    if any(not isinstance(stream, StructuredBitstream) for stream in streams):
        raise TypeError("every bitstream must be a StructuredBitstream")
    field_shape = streams[0].field_shape
    if any(stream.field_shape != field_shape for stream in streams[1:]):
        raise ValueError("batched coder inputs must share one field shape")
    workers = workspace_workers(max_workers, len(streams), math.prod(field_shape))

    def encode(stream):
        return compress_structured_bitstream(stream, zstd_level=zstd_level)

    encoded = tuple(bounded_map(encode, streams, workers))
    return tuple(item[0] for item in encoded), tuple(item[1] for item in encoded)


def decompress_structured_bitstream(
    container: bytes | bytearray | memoryview,
) -> StructuredBitstream:
    """Run C++ Zstd+Huffman decode, then rebuild the typed ECHO block objects."""

    metadata_bytes, symbols, unpred_bytes, _ = decompress_native(container)
    try:
        metadata = json.loads(metadata_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid ECHO coder metadata JSON") from exc
    if not isinstance(metadata, dict):
        raise ValueError("ECHO coder metadata must be a JSON object")
    return _rebuild_bitstream(metadata, symbols, unpred_bytes)


class _DecodedIterator:
    def __init__(self, iterator):
        self.iterator = iterator
        self.seconds = 0.0

    def __iter__(self):
        return self

    def __next__(self):
        started = time.perf_counter()
        try:
            return next(self.iterator)
        finally:
            self.seconds += time.perf_counter() - started

    def close(self):
        self.iterator.close()


def iter_decompress_structured_bitstreams(containers, *, max_workers=None):
    """Yield decoded fields in order; `seconds` records CPU-result wait time."""
    payloads = tuple(containers)
    if not payloads:
        raise ValueError("containers must contain at least one payload")
    from .backend import container_symbol_count

    points = max(container_symbol_count(payload) for payload in payloads)
    workers = workspace_workers(max_workers, len(payloads), points)
    return _DecodedIterator(
        bounded_map(decompress_structured_bitstream, payloads, workers)
    )


def decompress_structured_bitstreams(containers, *, max_workers=None):
    """Compatibility collection API; use the iterator for bounded batch decode."""
    return tuple(
        iter_decompress_structured_bitstreams(containers, max_workers=max_workers)
    )


__all__ = [
    "EntropyCodingStats",
    "compress_structured_bitstream",
    "compress_structured_bitstreams",
    "decompress_structured_bitstream",
    "decompress_structured_bitstreams",
    "iter_decompress_structured_bitstreams",
]
