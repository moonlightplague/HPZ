#pragma once

#include "hpz/hpz.hpp"

#include <cstdint>
#include <vector>

namespace hpz::detail {

constexpr int superblock = 1024;
constexpr int warp_size = 32;
constexpr int codes_per_superblock = superblock / warp_size;
constexpr uint32_t max_chunk = 1u << 28;
constexpr uint32_t min_chunk = 1u << 20;
constexpr uint32_t cell_limit = 1u << 21;

constexpr uint32_t superblocks(uint32_t count) {
    return (count + superblock - 1) / superblock;
}

struct PositionParams {
    float lo[3]{}, step[3]{}, inv[3]{}, bound[3]{};
    uint32_t cmax[3]{};
    uint8_t bits{};
};

struct Stream {
    std::vector<uint8_t> codes;
    std::vector<uint16_t> sizes;
    std::vector<uint32_t> words;
};

struct PositionChunk {
    uint32_t n{}, runs{};
    PositionParams params;
    Stream cells, counts;
    std::vector<uint32_t> totals;
};

struct ChunkEntry {
    size_t offset, bytes;
    uint32_t n, crc;
};

struct Directory {
    uint64_t particles;
    std::vector<ChunkEntry> chunks;
};

std::vector<uint8_t> begin_file(const Options &options, uint64_t n, uint32_t chunks);
void append_chunk(std::vector<uint8_t> &file, uint32_t index, const PositionChunk &chunk);
Directory read_directory(const uint8_t *buf, size_t len);
PositionChunk read_chunk(const uint8_t *buf, const ChunkEntry &entry);

} // namespace hpz::detail
