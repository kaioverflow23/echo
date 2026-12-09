#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define ECHO_CODER_API __declspec(dllexport)
#else
#define ECHO_CODER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct echo_coder_stats {
    uint64_t symbol_count;
    uint64_t unique_symbol_count;
    uint64_t huffman_bit_count;
    uint64_t huffman_bitstream_bytes;
    uint64_t codebook_bytes;
    uint64_t metadata_bytes;
    uint64_t pre_zstd_bytes;
    uint64_t zstd_payload_bytes;
    uint64_t container_bytes;
    uint64_t unpred_raw_bytes;
    uint64_t unpred_zstd_bytes;
    int32_t zstd_level;
} echo_coder_stats;

ECHO_CODER_API void *echo_coder_create(int32_t zstd_level);

ECHO_CODER_API int echo_coder_add_symbols(
    void *handle,
    const int64_t *symbols,
    size_t symbol_count);

ECHO_CODER_API int echo_coder_add_unpred_bytes(
    void *handle,
    const uint8_t *values,
    size_t value_bytes);

ECHO_CODER_API int echo_coder_finish(
    void *handle,
    const uint8_t *metadata,
    size_t metadata_size,
    uint8_t **output,
    size_t *output_size,
    echo_coder_stats *stats);

ECHO_CODER_API int echo_coder_decompress(
    const uint8_t *container,
    size_t container_size,
    uint8_t **metadata,
    size_t *metadata_size,
    int64_t **symbols,
    size_t *symbol_count,
    uint8_t **unpred_values,
    size_t *unpred_value_bytes,
    echo_coder_stats *stats);

// Symbols are written into the caller-owned buffer. Metadata and raw bytes
// retain the allocation/free contract of echo_coder_decompress.
ECHO_CODER_API int echo_coder_decompress_into(
    const uint8_t *container, size_t container_size,
    uint8_t **metadata, size_t *metadata_size,
    int64_t *symbols, size_t symbol_capacity,
    uint8_t **unpred_values, size_t *unpred_value_bytes, echo_coder_stats *stats);

ECHO_CODER_API void echo_coder_destroy(void *handle);
ECHO_CODER_API void echo_coder_free(void *buffer);
ECHO_CODER_API const char *echo_coder_last_error(void);

#ifdef __cplusplus
}
#endif
