#pragma once

#include "hpz/hpz.hpp"
#include "cuda_util.cuh"

namespace hpz::hpg_detail {

constexpr int superblock = 1024;
constexpr int warp_size = 32;
constexpr int codes_per_superblock = superblock / warp_size;
constexpr uint32_t max_chunk = 1u << 28;
constexpr uint32_t cell_limit = 1u << 21;
constexpr int token_symbols = 252;
constexpr int token_code_bits = 12;
constexpr int gap_token_contexts = 9;

constexpr uint32_t superblocks(uint32_t count) {
    return (count + superblock - 1) / superblock;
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

struct PackedStream {
    uint8_t *codes;
    uint16_t *sizes;
    uint32_t *words;
};

} // namespace hpz::hpg_detail
