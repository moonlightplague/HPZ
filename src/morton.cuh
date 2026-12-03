#pragma once

#include <cstdint>

namespace hpz::detail {

__host__ __device__ inline uint64_t spread_bits(uint64_t value) {
    value &= 0x1fffff;
    value = (value | (value << 32)) & 0x001f00000000ffffull;
    value = (value | (value << 16)) & 0x001f0000ff0000ffull;
    value = (value | (value << 8)) & 0x100f00f00f00f00full;
    value = (value | (value << 4)) & 0x10c30c30c30c30c3ull;
    return (value | (value << 2)) & 0x1249249249249249ull;
}

__host__ __device__ inline uint32_t compact_bits(uint64_t value) {
    value &= 0x1249249249249249ull;
    value = (value ^ (value >> 2)) & 0x10c30c30c30c30c3ull;
    value = (value ^ (value >> 4)) & 0x100f00f00f00f00full;
    value = (value ^ (value >> 8)) & 0x001f0000ff0000ffull;
    value = (value ^ (value >> 16)) & 0x001f00000000ffffull;
    return static_cast<uint32_t>((value ^ (value >> 32)) & 0x1fffff);
}

__host__ __device__ inline uint64_t morton(uint32_t x, uint32_t y, uint32_t z) {
    return spread_bits(x) | (spread_bits(y) << 1) | (spread_bits(z) << 2);
}

__host__ __device__ inline uint32_t spread_ten_bits(uint32_t value) {
    value &= 0x3ffu;
    value = (value | (value << 16)) & 0x030000ffu;
    value = (value | (value << 8)) & 0x0300f00fu;
    value = (value | (value << 4)) & 0x030c30c3u;
    return (value | (value << 2)) & 0x09249249u;
}

__host__ __device__ inline uint32_t morton32(uint32_t x, uint32_t y, uint32_t z) {
    return spread_ten_bits(x) | (spread_ten_bits(y) << 1) | (spread_ten_bits(z) << 2) |
           ((x & 0x400u) << 20) | ((y & 0x400u) << 21);
}

} // namespace hpz::detail
