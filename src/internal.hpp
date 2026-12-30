#pragma once

#include "hpz/hpz.hpp"
#include "cuda_util.cuh"

#include <cstdint>
#include <future>
#include <memory>
#include <vector>

namespace hpz::detail {

constexpr int superblock = 1024;
constexpr uint32_t local_tile_size = 4096;
constexpr uint32_t local_tile_slots = local_tile_size / superblock;
constexpr uint32_t local_tile_count(uint32_t n) {
    return (n + local_tile_size - 1) / local_tile_size;
}

constexpr int warp_size = 32;
constexpr int codes_per_superblock = superblock / warp_size;
constexpr uint32_t max_chunk = 1u << 28;
constexpr uint32_t min_chunk = 1u << 20;
constexpr uint32_t cell_limit = 1u << 21;
constexpr int token_symbols = 252;
constexpr int token_code_bits = 12;
constexpr int gap_token_contexts = 9;

constexpr uint32_t superblocks(uint32_t count) {
    return (count + superblock - 1) / superblock;
}

constexpr bool supported_tile(uint32_t tile) {
    return tile == 1024 || tile == 2048 || tile == 4096;
}

struct PositionParams {
    float lo[3]{}, step[3]{}, inv[3]{}, bound[3]{};
    uint32_t cmax[3]{};
    uint8_t bits{};
};

struct VelocityParams {
    float step[3]{}, inv[3]{}, bound[3]{};
    int32_t offset[3]{};
    uint8_t bits{}, key_bits{}, shift{};
};

enum class Scheme : uint8_t { Position, Multiset, Lorenzo };

struct PackedStream {
    uint8_t *codes;
    uint16_t *sizes;
    uint32_t *words;
};

struct Stream {
    std::vector<uint8_t> codes;
    std::vector<uint16_t> sizes;
    bool token{};

    // Encode directly into GPU storage until the final file offset is known.
    // Decode borrows potentially unaligned bytes from the caller's HPZ file.
    size_t word_count{};
    std::unique_ptr<DeviceBuffer<uint32_t>> encoded;
    const uint8_t *file_words = nullptr;

    // Sliced encoders know the exact layout before writing. Leading padding
    // aligns the payload without inserting any bytes into the file.
    uint32_t device_codes{}, device_sizes{};

    size_t code_count() const { return device_sizes ? device_codes : codes.size(); }
    size_t size_count() const { return device_sizes ? device_sizes : sizes.size(); }
    size_t prefix_bytes() const { return code_count() + size_count() * sizeof(uint16_t); }
    size_t padding() const { return (4 - prefix_bytes() % 4) % 4; }

    PackedStream allocate_packed(uint32_t selectors, uint32_t blocks, size_t words) {
        device_codes = selectors;
        device_sizes = blocks;
        word_count = words;
        const size_t prefix_words = (padding() + prefix_bytes()) / sizeof(uint32_t);
        encoded = std::make_unique<DeviceBuffer<uint32_t>>(prefix_words + words);
        auto *start = reinterpret_cast<uint8_t *>(encoded->get()) + padding();
        return {start, reinterpret_cast<uint16_t *>(start + selectors), encoded->get() + prefix_words};
    }

    uint32_t *allocate_words(size_t count) {
        word_count = count;
        encoded = std::make_unique<DeviceBuffer<uint32_t>>(count);
        return encoded->get();
    }

    void upload_words(uint32_t *destination) const {
        cuda_transfer(destination, file_words, word_count * sizeof(uint32_t), cudaMemcpyHostToDevice);
    }
};

inline size_t stream_bytes(const Stream &stream) {
    return stream.prefix_bytes() + stream.word_count * sizeof(uint32_t);
}

struct Exception {
    uint32_t row;
    uint8_t field;
    float value;
};

struct Chunk {
    uint32_t n{}, runs{}, segments{};
    uint32_t tile{};
    Scheme scheme = Scheme::Position;
    bool sliced_velocities{};
    bool local_offsets{};
    std::vector<uint64_t> tile_bases;
    PositionParams position;
    VelocityParams velocity;
    Stream cells, counts;
    std::array<Stream, 3> residuals;
    Stream gaps;
    std::vector<uint32_t> totals;
    std::vector<uint16_t> tile_runs;
    std::vector<Exception> exceptions;
};

struct ChunkEntry {
    size_t offset, bytes;
    uint32_t n, crc;
};

struct Directory {
    uint64_t particles;
    bool positions_only;
    std::vector<ChunkEntry> chunks;
};

std::vector<uint8_t> begin_file(const Options &options, uint64_t n, uint32_t chunks);
// Serialize the same v1 headers for the host and device archive writers.
std::vector<uint8_t> device_chunk_header(const Chunk &chunk, std::vector<uint8_t> &directory,
                                         uint32_t index, size_t start, size_t &length, size_t &crc_offset);
class PendingChunkCrc {
public:
    // Keep the payload address valid until finish() or destruction.
    void start(const uint8_t *payload, size_t length, size_t crc_offset);
    void finish(std::vector<uint8_t> &file);

private:
    size_t offset_{};
    std::future<uint32_t> crc_;
};

class OutputPreparation;
void append_chunk(std::vector<uint8_t> &file, uint32_t index, uint32_t chunks, const Chunk &chunk,
                  PendingChunkCrc *pending_crc = nullptr, OutputPreparation *preparation = nullptr);
Directory read_directory(const uint8_t *buf, size_t len);
Chunk read_chunk(const uint8_t *buf, const ChunkEntry &entry, bool positions_only);

} // namespace hpz::detail
