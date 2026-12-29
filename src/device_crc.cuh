#pragma once

#include "cuda_util.cuh"
#include <array>

namespace hpz::detail {

// Each table advances the reflected IEEE CRC by 2^k zero words. Build
// successive powers by applying the previous table twice to each basis byte.
constexpr int crc_threads = 256;
constexpr int crc_stripes = 16;
constexpr int crc_bytes = crc_threads * crc_stripes * 4;
struct CrcShift {
    uint32_t table[4][256];

    __host__ __device__ uint32_t operator()(uint32_t v) const {
        return table[0][v & 255] ^ table[1][v >> 8 & 255] ^ table[2][v >> 16 & 255] ^ table[3][v >> 24];
    }
};

inline const auto &crc_shifts() {
    static const auto shifts = [] {
        std::array<CrcShift, 21> powers;
        for (int byte = 0; byte < 4; ++byte)
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t v = i << (8 * byte);
                for (int bit = 0; bit < 32; ++bit)
                    v = (v >> 1) ^ ((v & 1) ? 0xedb88320u : 0);
                powers[0].table[byte][i] = v;
            }
        for (size_t k = 1; k < powers.size(); ++k) {
            const auto &previous = powers[k - 1];
            for (int byte = 0; byte < 4; ++byte)
                for (uint32_t i = 0; i < 256; ++i)
                    powers[k].table[byte][i] = previous(previous.table[byte][i]);
        }
        return powers;
    }();
    return shifts;
}

// Combine adjacent columns, advancing the left one past its right neighbor.
// A column holds every 256th word (or every 256th partial CRC).
template<int Base>
__device__ uint32_t crc_reduce(uint32_t value, const CrcShift *powers) {
    __shared__ uint32_t warps[8];
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const auto right = __shfl_down_sync(0xffffffff, value, 1 << k);
        value = powers[Base + k](value) ^ right;
    }
    if (!lane)
        warps[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = lane < 8 ? warps[lane] : 0;
#pragma unroll
        for (int k = 5; k < 8; ++k) {
            const auto right = __shfl_down_sync(0xffffffff, value, 1 << (k - 5));
            value = powers[Base + k](value) ^ right;
        }
    }
    return value;
}

struct CrcRegion {
    size_t start, bytes, crc_offset;
    uint32_t partial, blocks;
};

// Pad on the left, so a partial first block requires no CRC correction
// at the end. Fold the initial all-ones state into the first four bytes.
__global__ void crc_partials(const uint8_t *file, const CrcRegion *regions,
                             uint32_t *partial, const CrcShift *powers) {
    const auto region = regions[blockIdx.y];
    if (blockIdx.x >= region.blocks)
        return;
    const auto *src = file + region.start;
    const int64_t first = int64_t(region.bytes) - int64_t(region.blocks - blockIdx.x) * crc_bytes;
    uint32_t state = 0;
#pragma unroll 4
    for (int j = 0; j < crc_stripes; ++j) {
        const int64_t i = first + (threadIdx.x + j * crc_threads) * 4;
        uint32_t word = 0;
        if (i >= 4) {
            memcpy(&word, src + i, 4);
        } else if (i > -4) {
            for (int b = 0; b < 4; ++b)
                if (i + b >= 0)
                    word |= uint32_t(src[i + b] ^ (i + b < 4 ? 255 : 0)) << (8 * b);
        }
        state = powers[8](state) ^ word;
    }
    state = crc_reduce<0>(state, powers);
    if (!threadIdx.x)
        partial[region.partial + blockIdx.x] = state;
}

__global__ void crc_finish(uint8_t *file, const CrcRegion *regions,
                           const uint32_t *partial, const CrcShift *powers) {
    const auto region = regions[blockIdx.x];
    uint32_t state = 0;
    const int padding = (-region.blocks) & (crc_threads - 1);
    for (int i = int(threadIdx.x) - padding; i < int(region.blocks); i += crc_threads)
        state = powers[20](state) ^ (i < 0 ? 0 : partial[region.partial + i]);
    state = crc_reduce<12>(state, powers);
    if (!threadIdx.x)
        *reinterpret_cast<uint32_t *>(file + region.crc_offset) = ~powers[0](state);
}

} // namespace hpz::detail
