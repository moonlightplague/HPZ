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

} // namespace hpz::detail
