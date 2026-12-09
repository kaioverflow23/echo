"""Native C++ Huffman+Zstd backend for ECHO quantization symbols."""

from .backend import (
    CppHuffmanZstdEncoder,
    EntropyCodingStats,
    backend_library_path,
)
from .stream import (
    compress_structured_bitstream,
    compress_structured_bitstreams,
    decompress_structured_bitstream,
    decompress_structured_bitstreams,
    iter_decompress_structured_bitstreams,
)

__all__ = [
    "CppHuffmanZstdEncoder",
    "EntropyCodingStats",
    "backend_library_path",
    "compress_structured_bitstream",
    "compress_structured_bitstreams",
    "decompress_structured_bitstream",
    "decompress_structured_bitstreams",
    "iter_decompress_structured_bitstreams",
]
