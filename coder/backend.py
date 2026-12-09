"""Thin ctypes bridge for the C++17 Huffman+Zstd coder."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import struct
import tempfile
import threading

import torch

from utils.cpu_memory import workspace_workers
from utils.memory_guard import start_memory_guard


_PACKAGE_ROOT = Path(__file__).resolve().parent
_SOURCES = (
    _PACKAGE_ROOT / "src" / "echo_coder.cpp",
    _PACKAGE_ROOT / "src" / "echo_coder.hpp",
)
_BUILD_LOCK = threading.Lock()
_LIBRARY: ctypes.CDLL | None = None


@dataclass(frozen=True)
class EntropyCodingStats:
    """Sizes reported directly by the C++ field-global coder."""

    symbol_count: int
    unique_symbol_count: int
    huffman_bit_count: int
    huffman_bitstream_bytes: int
    codebook_bytes: int
    metadata_bytes: int
    pre_zstd_bytes: int
    zstd_payload_bytes: int
    container_bytes: int
    unpred_raw_bytes: int
    unpred_zstd_bytes: int
    zstd_level: int

    @property
    def huffman_bits_per_symbol(self) -> float:
        return self.huffman_bit_count / self.symbol_count

    @property
    def compressed_bits_per_symbol(self) -> float:
        return 8.0 * self.container_bytes / self.symbol_count


class _CStats(ctypes.Structure):
    _fields_ = [
        ("symbol_count", ctypes.c_uint64),
        ("unique_symbol_count", ctypes.c_uint64),
        ("huffman_bit_count", ctypes.c_uint64),
        ("huffman_bitstream_bytes", ctypes.c_uint64),
        ("codebook_bytes", ctypes.c_uint64),
        ("metadata_bytes", ctypes.c_uint64),
        ("pre_zstd_bytes", ctypes.c_uint64),
        ("zstd_payload_bytes", ctypes.c_uint64),
        ("container_bytes", ctypes.c_uint64),
        ("unpred_raw_bytes", ctypes.c_uint64),
        ("unpred_zstd_bytes", ctypes.c_uint64),
        ("zstd_level", ctypes.c_int32),
    ]


def _stats(value: _CStats) -> EntropyCodingStats:
    return EntropyCodingStats(
        symbol_count=int(value.symbol_count),
        unique_symbol_count=int(value.unique_symbol_count),
        huffman_bit_count=int(value.huffman_bit_count),
        huffman_bitstream_bytes=int(value.huffman_bitstream_bytes),
        codebook_bytes=int(value.codebook_bytes),
        metadata_bytes=int(value.metadata_bytes),
        pre_zstd_bytes=int(value.pre_zstd_bytes),
        zstd_payload_bytes=int(value.zstd_payload_bytes),
        container_bytes=int(value.container_bytes),
        unpred_raw_bytes=int(value.unpred_raw_bytes),
        unpred_zstd_bytes=int(value.unpred_zstd_bytes),
        zstd_level=int(value.zstd_level),
    )


def _source_digest() -> str:
    digest = hashlib.sha256()
    digest.update(b"echo-coder-cxx17-o3-field-global-zstd-unpred")
    for path in _SOURCES:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:20]


def _default_library_path() -> Path:
    suffix = ".dylib" if os.uname().sysname == "Darwin" else ".so"
    return Path(tempfile.gettempdir()) / "echo-coder" / _source_digest() / f"libecho_coder{suffix}"


def _build_library(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    command = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        str(_SOURCES[0]),
        "-I",
        str(_PACKAGE_ROOT / "src"),
        "-lzstd",
        "-o",
        str(temporary),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "failed to build ECHO C++ coder:\n" + completed.stderr.strip()
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _configure_library(library: ctypes.CDLL) -> None:
    library.echo_coder_create.argtypes = [ctypes.c_int32]
    library.echo_coder_create.restype = ctypes.c_void_p
    library.echo_coder_add_symbols.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
    ]
    library.echo_coder_add_symbols.restype = ctypes.c_int
    library.echo_coder_add_unpred_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
    ]
    library.echo_coder_add_unpred_bytes.restype = ctypes.c_int
    library.echo_coder_finish.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CStats),
    ]
    library.echo_coder_finish.restype = ctypes.c_int
    library.echo_coder_decompress.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CStats),
    ]
    library.echo_coder_decompress.restype = ctypes.c_int
    if not hasattr(library, "echo_coder_decompress_into"):
        raise RuntimeError(
            "ECHO coder library is outdated; rebuild it from the coder directory "
            "with CMake and update ECHO_CODER_LIBRARY"
        )
    library.echo_coder_decompress_into.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(_CStats),
    ]
    library.echo_coder_decompress_into.restype = ctypes.c_int
    library.echo_coder_destroy.argtypes = [ctypes.c_void_p]
    library.echo_coder_destroy.restype = None
    library.echo_coder_free.argtypes = [ctypes.c_void_p]
    library.echo_coder_free.restype = None
    library.echo_coder_last_error.argtypes = []
    library.echo_coder_last_error.restype = ctypes.c_char_p


def _library() -> ctypes.CDLL:
    global _LIBRARY
    start_memory_guard()
    if _LIBRARY is not None:
        return _LIBRARY
    with _BUILD_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        override = os.environ.get("ECHO_CODER_LIBRARY")
        path = Path(override).expanduser().resolve() if override else _default_library_path()
        if not path.is_file():
            if override:
                raise FileNotFoundError(f"ECHO_CODER_LIBRARY does not exist: {path}")
            _build_library(path)
        library = ctypes.CDLL(str(path))
        _configure_library(library)
        _LIBRARY = library
        return library


def _error(library: ctypes.CDLL, operation: str) -> RuntimeError:
    raw = library.echo_coder_last_error()
    message = raw.decode("utf-8", "replace") if raw else "unknown error"
    return RuntimeError(f"C++ coder {operation} failed: {message}")


def backend_library_path() -> Path:
    override = os.environ.get("ECHO_CODER_LIBRARY")
    return Path(override).expanduser().resolve() if override else _default_library_path()


class CppHuffmanZstdEncoder:
    """Streaming owner of one native C++ symbol session."""

    def __init__(self, *, zstd_level: int = 3) -> None:
        self._library = _library()
        self._handle = self._library.echo_coder_create(int(zstd_level))
        if not self._handle:
            raise _error(self._library, "create")
        self._finished = False
        self._submitted_symbols = 0
        self._submitted_unpred_bytes = 0

    @property
    def submitted_symbol_count(self) -> int:
        return self._submitted_symbols

    def add_symbols(self, symbols: torch.Tensor) -> None:
        if self._handle is None or self._finished:
            raise RuntimeError("C++ coder session is closed or finished")
        if not isinstance(symbols, torch.Tensor):
            raise TypeError("symbols must be a torch.Tensor")
        if symbols.dtype != torch.int64:
            raise TypeError("symbols must have dtype torch.int64")
        contiguous = symbols.detach().reshape(-1).to(device="cpu").contiguous()
        count = contiguous.numel()
        pointer = ctypes.cast(contiguous.data_ptr(), ctypes.POINTER(ctypes.c_int64))
        status = self._library.echo_coder_add_symbols(
            self._handle,
            pointer,
            count,
        )
        if status != 0:
            raise _error(self._library, "add_symbols")
        self._submitted_symbols += count

    @property
    def submitted_unpred_bytes(self) -> int:
        return self._submitted_unpred_bytes

    def add_unpred_bytes(self, values: torch.Tensor) -> None:
        """Submit exact raw fallback bytes for a separate native Zstd frame."""

        if self._handle is None or self._finished:
            raise RuntimeError("C++ coder session is closed or finished")
        if not isinstance(values, torch.Tensor):
            raise TypeError("unpred values must be a torch.Tensor")
        if values.dtype != torch.uint8:
            raise TypeError("unpred values must have dtype torch.uint8")
        contiguous = values.detach().reshape(-1).to(device="cpu").contiguous()
        count = contiguous.numel()
        pointer = (
            ctypes.cast(contiguous.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
            if count
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        status = self._library.echo_coder_add_unpred_bytes(
            self._handle,
            pointer,
            count,
        )
        if status != 0:
            raise _error(self._library, "add_unpred_bytes")
        self._submitted_unpred_bytes += count

    def finish(self, metadata: bytes) -> tuple[bytes, EntropyCodingStats]:
        if self._handle is None or self._finished:
            raise RuntimeError("C++ coder session is closed or finished")
        if not metadata:
            raise ValueError("metadata must be non-empty")
        metadata_buffer = (ctypes.c_uint8 * len(metadata)).from_buffer_copy(metadata)
        output = ctypes.POINTER(ctypes.c_uint8)()
        output_size = ctypes.c_size_t()
        native_stats = _CStats()
        status = self._library.echo_coder_finish(
            self._handle,
            metadata_buffer,
            len(metadata),
            ctypes.byref(output),
            ctypes.byref(output_size),
            ctypes.byref(native_stats),
        )
        if status != 0:
            raise _error(self._library, "finish")
        try:
            payload = ctypes.string_at(output, output_size.value)
        finally:
            self._library.echo_coder_free(output)
        self._finished = True
        return payload, _stats(native_stats)

    def close(self) -> None:
        if self._handle is not None:
            self._library.echo_coder_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "CppHuffmanZstdEncoder":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def container_symbol_count(container):
    if not isinstance(container, (bytes, bytearray)):
        container = bytes(container)
    if len(container) < 50 or bytes(container[:8]) != b"ECHOBZ\x00\x00":
        raise ValueError("invalid or truncated ECHO container")
    count = struct.unpack_from("<Q", container, 38)[0]
    if count == 0:
        raise ValueError("empty ECHO symbol stream")
    return count


def decompress_native(container):
    """Decode symbols directly into caller-owned contiguous Torch storage."""
    count = container_symbol_count(container)
    workspace_workers(1, 1, count)
    library = _library()
    data = bytes(container)
    input_buffer = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    symbols = torch.empty(count, dtype=torch.int64)
    metadata = ctypes.POINTER(ctypes.c_uint8)()
    metadata_size = ctypes.c_size_t()
    unpred_values = ctypes.POINTER(ctypes.c_uint8)()
    unpred_value_bytes = ctypes.c_size_t()
    native_stats = _CStats()
    status = library.echo_coder_decompress_into(
        input_buffer,
        len(data),
        ctypes.byref(metadata),
        ctypes.byref(metadata_size),
        ctypes.cast(symbols.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        count,
        ctypes.byref(unpred_values),
        ctypes.byref(unpred_value_bytes),
        ctypes.byref(native_stats),
    )
    if status != 0:
        raise _error(library, "decompress")
    try:
        metadata_bytes = ctypes.string_at(metadata, metadata_size.value)
        raw = torch.empty(unpred_value_bytes.value, dtype=torch.uint8)
        if raw.numel():
            ctypes.memmove(raw.data_ptr(), unpred_values, raw.numel())
    finally:
        library.echo_coder_free(metadata)
        library.echo_coder_free(unpred_values)
    return metadata_bytes, symbols, raw, _stats(native_stats)


__all__ = [
    "CppHuffmanZstdEncoder",
    "EntropyCodingStats",
    "backend_library_path",
    "decompress_native",
    "container_symbol_count",
]
