#include "echo_coder.hpp"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr std::array<uint8_t, 8> kContainerMagic = {'E', 'C', 'H', 'O', 'B', 'Z', 0, 0};
constexpr std::array<uint8_t, 8> kResidualMagic = {'E', 'C', 'H', 'O', 'H', 'F', 0, 0};
constexpr uint16_t kFlagUnpred = 1;
constexpr size_t kContainerHeaderSize = 50;
constexpr size_t kResidualHeaderSize = 28;
constexpr size_t kFrameHeaderSize = 40;
constexpr size_t kCodebookEntrySize = 10;

thread_local std::string g_last_error;

struct EncodedFrame {
    uint64_t raw_size = 0;
    uint64_t symbol_count = 0;
    uint64_t bit_count = 0;
    uint32_t codebook_count = 0;
    uint32_t checksum = 0;
    std::vector<uint8_t> compressed;
};

struct Session {
    explicit Session(int32_t level) : zstd_level(level) {}
    int32_t zstd_level;
    bool finished = false;
    uint64_t symbol_count = 0;
    uint64_t codebook_entries = 0;
    uint64_t huffman_bit_count = 0;
    uint64_t huffman_bytes = 0;
    uint64_t raw_residual_bytes = 0;
    uint64_t compressed_residual_bytes = 0;
    std::vector<EncodedFrame> frames;
    std::vector<uint8_t> unpred_bytes;
    bool unpred_submitted = false;
};

struct Node {
    uint64_t frequency = 0;
    int64_t minimum_symbol = 0;
    uint64_t serial = 0;
    bool leaf = false;
    int64_t symbol = 0;
    Node *left = nullptr;
    Node *right = nullptr;
};

struct NodeGreater {
    bool operator()(const Node *lhs, const Node *rhs) const {
        if (lhs->frequency != rhs->frequency) return lhs->frequency > rhs->frequency;
        if (lhs->minimum_symbol != rhs->minimum_symbol) {
            return lhs->minimum_symbol > rhs->minimum_symbol;
        }
        return lhs->serial > rhs->serial;
    }
};

struct HuffmanResult {
    std::map<int64_t, uint16_t> lengths;
    uint64_t bit_count = 0;
    std::vector<uint8_t> bytes;
};

void set_error(const std::string &message) { g_last_error = message; }

void append_u16(std::vector<uint8_t> &out, uint16_t value) {
    out.push_back(static_cast<uint8_t>(value));
    out.push_back(static_cast<uint8_t>(value >> 8));
}

void append_u32(std::vector<uint8_t> &out, uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<uint8_t>(value >> shift));
    }
}

void append_u64(std::vector<uint8_t> &out, uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<uint8_t>(value >> shift));
    }
}

void append_i64(std::vector<uint8_t> &out, int64_t value) {
    append_u64(out, static_cast<uint64_t>(value));
}

class Reader {
   public:
    Reader(const uint8_t *data, size_t size) : data_(data), size_(size) {}

    const uint8_t *take(size_t count) {
        if (count > size_ - position_) throw std::runtime_error("truncated coder payload");
        const uint8_t *result = data_ + position_;
        position_ += count;
        return result;
    }

    uint16_t u16() {
        const uint8_t *p = take(2);
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    }

    uint32_t u32() {
        const uint8_t *p = take(4);
        uint32_t result = 0;
        for (unsigned i = 0; i < 4; ++i) result |= static_cast<uint32_t>(p[i]) << (8 * i);
        return result;
    }

    uint64_t u64() {
        const uint8_t *p = take(8);
        uint64_t result = 0;
        for (unsigned i = 0; i < 8; ++i) result |= static_cast<uint64_t>(p[i]) << (8 * i);
        return result;
    }

    int64_t i64() { return static_cast<int64_t>(u64()); }
    size_t remaining() const { return size_ - position_; }
    size_t position() const { return position_; }

   private:
    const uint8_t *data_;
    size_t size_;
    size_t position_ = 0;
};

uint32_t crc32(const uint8_t *data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

bool increment_binary(std::vector<uint8_t> &bits) {
    for (size_t i = bits.size(); i > 0; --i) {
        if (bits[i - 1] == 0) {
            bits[i - 1] = 1;
            std::fill(bits.begin() + static_cast<std::ptrdiff_t>(i), bits.end(), 0);
            return true;
        }
    }
    return false;
}

std::map<int64_t, std::vector<uint8_t>> canonical_codes(
    const std::map<int64_t, uint16_t> &lengths) {
    if (lengths.empty()) throw std::runtime_error("empty Huffman codebook");
    if (lengths.size() == 1 && lengths.begin()->second == 0) {
        return {{lengths.begin()->first, {}}};
    }
    std::vector<std::pair<uint16_t, int64_t>> ordered;
    ordered.reserve(lengths.size());
    for (const auto &[symbol, length] : lengths) {
        if (length == 0) throw std::runtime_error("zero Huffman length in a non-constant tree");
        ordered.emplace_back(length, symbol);
    }
    std::sort(ordered.begin(), ordered.end());
    std::vector<uint8_t> current(ordered.front().first, 0);
    std::map<int64_t, std::vector<uint8_t>> codes;
    for (size_t i = 0; i < ordered.size(); ++i) {
        const auto [length, symbol] = ordered[i];
        if (current.size() != length) throw std::runtime_error("invalid canonical Huffman length order");
        codes.emplace(symbol, current);
        if (i + 1 < ordered.size()) {
            if (!increment_binary(current)) throw std::runtime_error("oversubscribed Huffman codebook");
            const uint16_t next_length = ordered[i + 1].first;
            if (next_length < current.size()) throw std::runtime_error("decreasing Huffman code length");
            current.resize(next_length, 0);
        }
    }
    return codes;
}

HuffmanResult huffman_encode(const int64_t *symbols, size_t symbol_count) {
    if (symbol_count == 0) throw std::runtime_error("cannot Huffman encode an empty symbol stream");
    std::unordered_map<int64_t, uint64_t> frequencies;
    frequencies.reserve(std::min<size_t>(symbol_count / 4 + 1, 65536));
    for (size_t i = 0; i < symbol_count; ++i) ++frequencies[symbols[i]];

    HuffmanResult result;
    if (frequencies.size() == 1) {
        result.lengths.emplace(frequencies.begin()->first, 0);
        return result;
    }

    std::vector<std::pair<int64_t, uint64_t>> ordered_frequencies;
    ordered_frequencies.reserve(frequencies.size());
    for (const auto &[symbol, frequency] : frequencies) {
        ordered_frequencies.emplace_back(symbol, frequency);
    }
    std::sort(ordered_frequencies.begin(), ordered_frequencies.end());

    std::vector<std::unique_ptr<Node>> nodes;
    nodes.reserve(2 * ordered_frequencies.size());
    std::priority_queue<Node *, std::vector<Node *>, NodeGreater> queue;
    uint64_t serial = 0;
    for (const auto &[symbol, frequency] : ordered_frequencies) {
        auto node = std::make_unique<Node>();
        node->frequency = frequency;
        node->minimum_symbol = symbol;
        node->serial = serial++;
        node->leaf = true;
        node->symbol = symbol;
        queue.push(node.get());
        nodes.push_back(std::move(node));
    }
    while (queue.size() > 1) {
        Node *left = queue.top();
        queue.pop();
        Node *right = queue.top();
        queue.pop();
        if (std::numeric_limits<uint64_t>::max() - left->frequency < right->frequency) {
            throw std::overflow_error("Huffman frequency sum overflow");
        }
        auto parent = std::make_unique<Node>();
        parent->frequency = left->frequency + right->frequency;
        parent->minimum_symbol = std::min(left->minimum_symbol, right->minimum_symbol);
        parent->serial = serial++;
        parent->left = left;
        parent->right = right;
        queue.push(parent.get());
        nodes.push_back(std::move(parent));
    }

    std::vector<std::pair<Node *, uint32_t>> stack{{queue.top(), 0}};
    while (!stack.empty()) {
        auto [node, depth] = stack.back();
        stack.pop_back();
        if (node->leaf) {
            if (depth == 0 || depth > std::numeric_limits<uint16_t>::max()) {
                throw std::overflow_error("Huffman code length exceeds uint16 range");
            }
            result.lengths.emplace(node->symbol, static_cast<uint16_t>(depth));
        } else {
            stack.emplace_back(node->right, depth + 1);
            stack.emplace_back(node->left, depth + 1);
        }
    }

    const auto codes = canonical_codes(result.lengths);
    uint8_t current_byte = 0;
    unsigned filled = 0;
    for (size_t i = 0; i < symbol_count; ++i) {
        const int64_t symbol = symbols[i];
        const auto code_it = codes.find(symbol);
        if (code_it == codes.end()) throw std::runtime_error("missing Huffman symbol code");
        for (uint8_t bit : code_it->second) {
            current_byte |= static_cast<uint8_t>((bit & 1u) << (7 - filled));
            ++filled;
            ++result.bit_count;
            if (filled == 8) {
                result.bytes.push_back(current_byte);
                current_byte = 0;
                filled = 0;
            }
        }
    }
    if (filled != 0) result.bytes.push_back(current_byte);
    return result;
}

void huffman_decode(
    const std::map<int64_t, uint16_t> &lengths,
    const uint8_t *bytes,
    size_t byte_count,
    uint64_t bit_count,
    uint64_t symbol_count, int64_t *output, size_t capacity) {
    if (output == nullptr || symbol_count > capacity) {
        throw std::runtime_error("Huffman output exceeds caller buffer");
    }
    if (symbol_count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::overflow_error("decoded symbol count exceeds addressable memory");
    }
    const auto codes = canonical_codes(lengths);
    if (codes.size() == 1 && codes.begin()->second.empty()) {
        if (bit_count != 0 || byte_count != 0) {
            throw std::runtime_error("constant Huffman tree must have an empty bitstream");
        }
        std::fill_n(output, static_cast<size_t>(symbol_count), codes.begin()->first);
        return;
    }

    struct DecodeNode {
        int child[2] = {-1, -1};
        bool leaf = false;
        int64_t symbol = 0;
    };
    std::vector<DecodeNode> trie(1);
    for (const auto &[symbol, code] : codes) {
        int node = 0;
        for (uint8_t bit : code) {
            if (trie[node].leaf) throw std::runtime_error("Huffman prefix collision");
            int next = trie[node].child[bit];
            if (next < 0) {
                next = static_cast<int>(trie.size());
                trie[node].child[bit] = next;
                trie.emplace_back();
            }
            node = next;
        }
        if (trie[node].leaf || trie[node].child[0] >= 0 || trie[node].child[1] >= 0) {
            throw std::runtime_error("duplicate or prefix Huffman code");
        }
        trie[node].leaf = true;
        trie[node].symbol = symbol;
    }

    if (byte_count != (bit_count + 7) / 8) throw std::runtime_error("invalid Huffman byte count");
    size_t output_count = 0;
    int node = 0;
    for (uint64_t bit_index = 0; bit_index < bit_count; ++bit_index) {
        const uint8_t bit = static_cast<uint8_t>((bytes[bit_index / 8] >> (7 - bit_index % 8)) & 1u);
        node = trie[node].child[bit];
        if (node < 0) throw std::runtime_error("invalid Huffman bit prefix");
        if (trie[node].leaf) {
            if (output_count >= symbol_count) throw std::runtime_error("too many Huffman symbols");
            output[output_count++] = trie[node].symbol;
            node = 0;
        }
    }
    if (node != 0 || output_count != symbol_count) {
        throw std::runtime_error("Huffman stream ended before all symbols were decoded");
    }
    if (bit_count % 8 != 0 && byte_count != 0) {
        const uint8_t mask = static_cast<uint8_t>((1u << (8 - bit_count % 8)) - 1u);
        if ((bytes[byte_count - 1] & mask) != 0) throw std::runtime_error("non-zero Huffman padding bits");
    }
}

std::vector<uint8_t> zstd_compress(const std::vector<uint8_t> &source, int level) {
    const size_t bound = ZSTD_compressBound(source.size());
    std::vector<uint8_t> destination(bound);
    const size_t size = ZSTD_compress(
        destination.data(), destination.size(), source.data(), source.size(), level);
    if (ZSTD_isError(size)) {
        throw std::runtime_error(std::string("Zstd compression failed: ") + ZSTD_getErrorName(size));
    }
    destination.resize(size);
    return destination;
}

std::vector<uint8_t> zstd_decompress(
    const uint8_t *source, size_t source_size, uint64_t expected_size) {
    if (expected_size == 0 || expected_size > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("invalid Zstd decompressed size");
    }
    std::vector<uint8_t> destination(static_cast<size_t>(expected_size));
    const size_t size = ZSTD_decompress(
        destination.data(), destination.size(), source, source_size);
    if (ZSTD_isError(size)) {
        throw std::runtime_error(std::string("Zstd decompression failed: ") + ZSTD_getErrorName(size));
    }
    if (size != destination.size()) throw std::runtime_error("Zstd decompressed size mismatch");
    return destination;
}

EncodedFrame encode_frame(const int64_t *symbols, size_t symbol_count, int32_t zstd_level) {
    if (symbol_count == 0) throw std::runtime_error("cannot encode an empty residual frame");
    const HuffmanResult huffman = huffman_encode(symbols, symbol_count);
    if (huffman.lengths.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error("field Huffman codebook exceeds uint32 limit");
    }
    std::vector<uint8_t> raw;
    raw.reserve(
        kResidualHeaderSize + huffman.lengths.size() * kCodebookEntrySize +
        huffman.bytes.size());
    raw.insert(raw.end(), kResidualMagic.begin(), kResidualMagic.end());
    append_u32(raw, static_cast<uint32_t>(huffman.lengths.size()));
    append_u64(raw, symbol_count);
    append_u64(raw, huffman.bit_count);
    for (const auto &[symbol, length] : huffman.lengths) {
        append_i64(raw, symbol);
        append_u16(raw, length);
    }
    raw.insert(raw.end(), huffman.bytes.begin(), huffman.bytes.end());

    EncodedFrame frame;
    frame.raw_size = raw.size();
    frame.symbol_count = symbol_count;
    frame.bit_count = huffman.bit_count;
    frame.codebook_count = static_cast<uint32_t>(huffman.lengths.size());
    frame.checksum = crc32(raw.data(), raw.size());
    frame.compressed = zstd_compress(raw, zstd_level);
    return frame;
}

void decode_frame(const EncodedFrame &frame, int64_t *output, size_t capacity) {
    const std::vector<uint8_t> raw = zstd_decompress(
        frame.compressed.data(), frame.compressed.size(), frame.raw_size);
    if (crc32(raw.data(), raw.size()) != frame.checksum) {
        throw std::runtime_error("residual frame checksum mismatch");
    }
    Reader reader(raw.data(), raw.size());
    if (!std::equal(kResidualMagic.begin(), kResidualMagic.end(), reader.take(8))) {
        throw std::runtime_error("invalid field Huffman payload magic");
    }
    const uint32_t codebook_count = reader.u32();
    const uint64_t symbol_count = reader.u64();
    const uint64_t bit_count = reader.u64();
    if (codebook_count != frame.codebook_count || symbol_count != frame.symbol_count ||
        bit_count != frame.bit_count) {
        throw std::runtime_error("residual frame header does not match its container record");
    }
    std::map<int64_t, uint16_t> lengths;
    for (uint32_t i = 0; i < codebook_count; ++i) {
        const int64_t symbol = reader.i64();
        const uint16_t length = reader.u16();
        if (!lengths.emplace(symbol, length).second) {
            throw std::runtime_error("duplicate Huffman symbol in block codebook");
        }
    }
    const uint64_t expected_bit_bytes = (bit_count + 7) / 8;
    if (expected_bit_bytes != reader.remaining()) {
        throw std::runtime_error("field Huffman bitstream size mismatch");
    }
    const uint8_t *encoded_bits = reader.take(static_cast<size_t>(expected_bit_bytes));
    huffman_decode(
        lengths,
        encoded_bits,
        static_cast<size_t>(expected_bit_bytes),
        bit_count,
        symbol_count, output, capacity);
}

void fill_stats(
    echo_coder_stats *stats,
    uint64_t symbol_count,
    uint64_t unique_count,
    uint64_t bit_count,
    uint64_t huffman_bytes,
    uint64_t metadata_bytes,
    uint64_t pre_zstd_bytes,
    uint64_t zstd_bytes,
    uint64_t container_bytes,
    uint64_t unpred_raw_bytes,
    uint64_t unpred_zstd_bytes,
    int32_t zstd_level) {
    if (stats == nullptr) return;
    std::memset(stats, 0, sizeof(*stats));
    stats->symbol_count = symbol_count;
    stats->unique_symbol_count = unique_count;
    stats->huffman_bit_count = bit_count;
    stats->huffman_bitstream_bytes = huffman_bytes;
    stats->codebook_bytes = unique_count * kCodebookEntrySize;
    stats->metadata_bytes = metadata_bytes;
    stats->pre_zstd_bytes = pre_zstd_bytes;
    stats->zstd_payload_bytes = zstd_bytes;
    stats->container_bytes = container_bytes;
    stats->unpred_raw_bytes = unpred_raw_bytes;
    stats->unpred_zstd_bytes = unpred_zstd_bytes;
    stats->zstd_level = zstd_level;
}

template <class Function>
int guarded(Function &&function) {
    try {
        g_last_error.clear();
        function();
        return 0;
    } catch (const std::exception &error) {
        set_error(error.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ coder failure");
        return -1;
    }
}

}  // namespace

extern "C" {

void *echo_coder_create(int32_t zstd_level) {
    try {
        g_last_error.clear();
        return new Session(zstd_level);
    } catch (const std::exception &error) {
        set_error(error.what());
        return nullptr;
    }
}

int echo_coder_add_symbols(void *handle, const int64_t *symbols, size_t symbol_count) {
    return guarded([&] {
        if (handle == nullptr) throw std::invalid_argument("coder handle is null");
        if (symbol_count != 0 && symbols == nullptr) throw std::invalid_argument("symbol pointer is null");
        auto *session = static_cast<Session *>(handle);
        if (session->finished) throw std::runtime_error("coder session is already finished");
        if (symbol_count == 0) throw std::invalid_argument("complete residual stream must contain symbols");
        if (!session->frames.empty()) {
            throw std::runtime_error(
                "field-global coder accepts exactly one complete residual stream");
        }
        EncodedFrame frame = encode_frame(symbols, symbol_count, session->zstd_level);
        if (std::numeric_limits<uint64_t>::max() - session->symbol_count < frame.symbol_count ||
            std::numeric_limits<uint64_t>::max() - session->codebook_entries < frame.codebook_count ||
            std::numeric_limits<uint64_t>::max() - session->huffman_bit_count < frame.bit_count ||
            std::numeric_limits<uint64_t>::max() - session->raw_residual_bytes < frame.raw_size ||
            std::numeric_limits<uint64_t>::max() - session->compressed_residual_bytes < frame.compressed.size()) {
            throw std::overflow_error("coder session statistics overflow");
        }
        session->symbol_count += frame.symbol_count;
        session->codebook_entries += frame.codebook_count;
        session->huffman_bit_count += frame.bit_count;
        session->huffman_bytes += (frame.bit_count + 7) / 8;
        session->raw_residual_bytes += frame.raw_size;
        session->compressed_residual_bytes += frame.compressed.size();
        session->frames.push_back(std::move(frame));
    });
}

int echo_coder_add_unpred_bytes(void *handle, const uint8_t *values, size_t value_bytes) {
    return guarded([&] {
        if (handle == nullptr) throw std::invalid_argument("coder handle is null");
        if (value_bytes != 0 && values == nullptr) {
            throw std::invalid_argument("unpred value pointer is null");
        }
        auto *session = static_cast<Session *>(handle);
        if (session->finished) throw std::runtime_error("coder session is already finished");
        if (session->unpred_submitted) {
            throw std::runtime_error("unpred byte stream was already submitted");
        }
        if (value_bytes == 0) {
            session->unpred_bytes.clear();
        } else {
            session->unpred_bytes.assign(values, values + value_bytes);
        }
        session->unpred_submitted = true;
    });
}

int echo_coder_finish(
    void *handle,
    const uint8_t *metadata,
    size_t metadata_size,
    uint8_t **output,
    size_t *output_size,
    echo_coder_stats *stats) {
    return guarded([&] {
        if (handle == nullptr || output == nullptr || output_size == nullptr) {
            throw std::invalid_argument("coder finish received a null argument");
        }
        if (metadata == nullptr || metadata_size == 0) throw std::invalid_argument("metadata is empty");
        auto *session = static_cast<Session *>(handle);
        if (session->finished) throw std::runtime_error("coder session is already finished");
        if (session->frames.empty()) throw std::runtime_error("coder session has no encoded residual frame");
        const std::vector<uint8_t> metadata_source(metadata, metadata + metadata_size);
        const std::vector<uint8_t> compressed_metadata = zstd_compress(
            metadata_source, session->zstd_level);
        const std::vector<uint8_t> compressed_unpred = session->unpred_bytes.empty()
            ? std::vector<uint8_t>{}
            : zstd_compress(session->unpred_bytes, session->zstd_level);
        std::vector<uint8_t> container;
        size_t container_capacity = kContainerHeaderSize + compressed_metadata.size();
        for (const auto &frame : session->frames) {
            if (frame.compressed.size() > std::numeric_limits<size_t>::max() - container_capacity - kFrameHeaderSize) {
                throw std::overflow_error("coder container size overflow");
            }
            container_capacity += kFrameHeaderSize + frame.compressed.size();
        }
        if (!compressed_unpred.empty()) {
            if (compressed_unpred.size() > std::numeric_limits<size_t>::max() - container_capacity - 20) {
                throw std::overflow_error("unpred container size overflow");
            }
            container_capacity += 20 + compressed_unpred.size();
        }
        container.reserve(container_capacity);
        container.insert(container.end(), kContainerMagic.begin(), kContainerMagic.end());
        append_u16(container, compressed_unpred.empty() ? 0 : kFlagUnpred);
        append_u32(container, static_cast<uint32_t>(session->zstd_level));
        append_u64(container, metadata_size);
        append_u64(container, compressed_metadata.size());
        append_u64(container, session->frames.size());
        append_u64(container, session->symbol_count);
        append_u32(container, crc32(metadata, metadata_size));
        container.insert(container.end(), compressed_metadata.begin(), compressed_metadata.end());
        for (const auto &frame : session->frames) {
            append_u64(container, frame.raw_size);
            append_u64(container, frame.compressed.size());
            append_u64(container, frame.symbol_count);
            append_u64(container, frame.bit_count);
            append_u32(container, frame.codebook_count);
            append_u32(container, frame.checksum);
            container.insert(container.end(), frame.compressed.begin(), frame.compressed.end());
        }
        if (!compressed_unpred.empty()) {
            append_u64(container, session->unpred_bytes.size());
            append_u64(container, compressed_unpred.size());
            append_u32(
                container,
                crc32(session->unpred_bytes.data(), session->unpred_bytes.size()));
            container.insert(container.end(), compressed_unpred.begin(), compressed_unpred.end());
        }

        auto *allocated = static_cast<uint8_t *>(std::malloc(container.size()));
        if (allocated == nullptr) throw std::bad_alloc();
        std::memcpy(allocated, container.data(), container.size());
        *output = allocated;
        *output_size = container.size();
        fill_stats(
            stats,
            session->symbol_count,
            session->codebook_entries,
            session->huffman_bit_count,
            session->huffman_bytes,
            metadata_size,
            metadata_size + session->raw_residual_bytes + session->unpred_bytes.size(),
            compressed_metadata.size() + session->compressed_residual_bytes + compressed_unpred.size(),
            container.size(),
            session->unpred_bytes.size(),
            compressed_unpred.size(),
            session->zstd_level);
        session->finished = true;
    });
}

static int decompress_impl(
    const uint8_t *container,
    size_t container_size,
    uint8_t **metadata,
    size_t *metadata_size,
    int64_t **symbols,
    size_t *symbol_count,
    uint8_t **unpred_values,
    size_t *unpred_value_bytes,
    echo_coder_stats *stats,
    int64_t *provided_symbols, size_t provided_capacity) {
    return guarded([&] {
        if (container == nullptr || metadata == nullptr || metadata_size == nullptr ||
            symbols == nullptr || symbol_count == nullptr || unpred_values == nullptr ||
            unpred_value_bytes == nullptr) {
            throw std::invalid_argument("coder decompress received a null argument");
        }
        if (container_size < kContainerHeaderSize) throw std::runtime_error("truncated ECHO coder container");
        Reader outer(container, container_size);
        if (!std::equal(kContainerMagic.begin(), kContainerMagic.end(), outer.take(8))) {
            throw std::runtime_error("invalid ECHO coder container magic");
        }
        const uint16_t flags = outer.u16();
        const int32_t zstd_level = static_cast<int32_t>(outer.u32());
        const uint64_t stored_metadata_size = outer.u64();
        const uint64_t compressed_metadata_size = outer.u64();
        const uint64_t frame_count = outer.u64();
        const uint64_t stored_symbol_count = outer.u64();
        const uint32_t metadata_crc = outer.u32();
        if ((flags & ~kFlagUnpred) != 0) {
            throw std::runtime_error("unsupported ECHO coder container flags");
        }
        if (stored_metadata_size == 0 || compressed_metadata_size == 0 || frame_count != 1 ||
            stored_symbol_count == 0 || compressed_metadata_size > outer.remaining()) {
            throw std::runtime_error("invalid field-global coder container counts");
        }
        const uint8_t *compressed_metadata = outer.take(static_cast<size_t>(compressed_metadata_size));
        const std::vector<uint8_t> decoded_metadata = zstd_decompress(
            compressed_metadata, compressed_metadata_size, stored_metadata_size);
        if (crc32(decoded_metadata.data(), decoded_metadata.size()) != metadata_crc) {
            throw std::runtime_error("ECHO coder metadata checksum mismatch");
        }
        if (stored_symbol_count > std::numeric_limits<size_t>::max()) {
            throw std::overflow_error("decoded symbol count exceeds addressable memory");
        }
        if (stored_symbol_count > std::numeric_limits<size_t>::max() / sizeof(int64_t)) {
            throw std::overflow_error("decoded symbol buffer is too large");
        }
        std::unique_ptr<int64_t, decltype(&std::free)> owned_symbols(nullptr, &std::free);
        int64_t *symbol_buffer = provided_symbols;
        if (provided_symbols != nullptr) {
            if (provided_capacity != stored_symbol_count) {
                throw std::runtime_error("caller symbol buffer size does not match container");
            }
        } else {
            owned_symbols.reset(static_cast<int64_t *>(std::malloc(stored_symbol_count * sizeof(int64_t))));
            if (!owned_symbols) throw std::bad_alloc();
            symbol_buffer = owned_symbols.get();
        }
        size_t decoded_count = 0;
        uint64_t total_codebook_entries = 0;
        uint64_t total_bit_count = 0;
        uint64_t total_huffman_bytes = 0;
        uint64_t total_raw_residual_bytes = 0;
        uint64_t total_compressed_residual_bytes = 0;
        for (uint64_t frame_index = 0; frame_index < frame_count; ++frame_index) {
            EncodedFrame frame;
            frame.raw_size = outer.u64();
            const uint64_t compressed_frame_size = outer.u64();
            frame.symbol_count = outer.u64();
            frame.bit_count = outer.u64();
            frame.codebook_count = outer.u32();
            frame.checksum = outer.u32();
            if (frame.raw_size == 0 || compressed_frame_size == 0 || frame.symbol_count == 0 ||
                frame.codebook_count == 0 || compressed_frame_size > outer.remaining()) {
                throw std::runtime_error("invalid compressed residual frame counts");
            }
            const uint8_t *frame_bytes = outer.take(static_cast<size_t>(compressed_frame_size));
            frame.compressed.assign(frame_bytes, frame_bytes + compressed_frame_size);
            if (frame.symbol_count > stored_symbol_count - decoded_count) {
                throw std::runtime_error("decoded frame exceeds caller symbol buffer");
            }
            decode_frame(frame, symbol_buffer + decoded_count,
                         static_cast<size_t>(stored_symbol_count) - decoded_count);
            decoded_count += static_cast<size_t>(frame.symbol_count);
            total_codebook_entries += frame.codebook_count;
            total_bit_count += frame.bit_count;
            total_huffman_bytes += (frame.bit_count + 7) / 8;
            total_raw_residual_bytes += frame.raw_size;
            total_compressed_residual_bytes += compressed_frame_size;
        }
        std::vector<uint8_t> decoded_unpred;
        uint64_t compressed_unpred_size = 0;
        if ((flags & kFlagUnpred) != 0) {
            const uint64_t raw_unpred_size = outer.u64();
            compressed_unpred_size = outer.u64();
            const uint32_t unpred_crc = outer.u32();
            if (raw_unpred_size == 0 || compressed_unpred_size == 0 ||
                compressed_unpred_size > outer.remaining()) {
                throw std::runtime_error("invalid unpred side-stream counts");
            }
            const uint8_t *compressed_unpred = outer.take(
                static_cast<size_t>(compressed_unpred_size));
            decoded_unpred = zstd_decompress(
                compressed_unpred,
                static_cast<size_t>(compressed_unpred_size),
                raw_unpred_size);
            if (crc32(decoded_unpred.data(), decoded_unpred.size()) != unpred_crc) {
                throw std::runtime_error("unpred side-stream checksum mismatch");
            }
        }
        if (outer.remaining() != 0 || decoded_count != stored_symbol_count) {
            throw std::runtime_error("residual frame count or decoded symbol total mismatch");
        }

        auto *metadata_buffer = static_cast<uint8_t *>(std::malloc(decoded_metadata.size()));
        auto *unpred_buffer = decoded_unpred.empty()
            ? nullptr
            : static_cast<uint8_t *>(std::malloc(decoded_unpred.size()));
        if (metadata_buffer == nullptr ||
            (!decoded_unpred.empty() && unpred_buffer == nullptr)) {
            std::free(metadata_buffer);
            std::free(unpred_buffer);
            throw std::bad_alloc();
        }
        std::memcpy(metadata_buffer, decoded_metadata.data(), decoded_metadata.size());
        if (!decoded_unpred.empty()) {
            std::memcpy(unpred_buffer, decoded_unpred.data(), decoded_unpred.size());
        }
        *metadata = metadata_buffer;
        *metadata_size = decoded_metadata.size();
        *symbols = provided_symbols != nullptr ? symbol_buffer : owned_symbols.release();
        *symbol_count = decoded_count;
        *unpred_values = unpred_buffer;
        *unpred_value_bytes = decoded_unpred.size();
        fill_stats(
            stats,
            stored_symbol_count,
            total_codebook_entries,
            total_bit_count,
            total_huffman_bytes,
            decoded_metadata.size(),
            decoded_metadata.size() + total_raw_residual_bytes + decoded_unpred.size(),
            compressed_metadata_size + total_compressed_residual_bytes + compressed_unpred_size,
            container_size,
            decoded_unpred.size(),
            compressed_unpred_size,
            zstd_level);
    });
}

int echo_coder_decompress(
    const uint8_t *container, size_t container_size,
    uint8_t **metadata, size_t *metadata_size, int64_t **symbols, size_t *symbol_count,
    uint8_t **unpred_values, size_t *unpred_value_bytes, echo_coder_stats *stats) {
    return decompress_impl(container, container_size, metadata, metadata_size,
                           symbols, symbol_count, unpred_values, unpred_value_bytes,
                           stats, nullptr, 0);
}

int echo_coder_decompress_into(
    const uint8_t *container, size_t container_size,
    uint8_t **metadata, size_t *metadata_size, int64_t *symbols, size_t symbol_capacity,
    uint8_t **unpred_values, size_t *unpred_value_bytes, echo_coder_stats *stats) {
    if (symbols == nullptr) { set_error("caller symbol buffer is null"); return -1; }
    int64_t *target = symbols;
    size_t count = 0;
    return decompress_impl(container, container_size, metadata, metadata_size,
                           &target, &count, unpred_values, unpred_value_bytes,
                           stats, symbols, symbol_capacity);
}

void echo_coder_destroy(void *handle) { delete static_cast<Session *>(handle); }
void echo_coder_free(void *buffer) { std::free(buffer); }
const char *echo_coder_last_error(void) { return g_last_error.c_str(); }
}  // extern "C"
