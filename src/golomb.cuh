#pragma once

#include "internal.hpp"

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

namespace hpz::detail {

constexpr int raw_code = 64;
constexpr int exp_code = 128;
constexpr int raw64_code = 192;
constexpr uint32_t max_rice_zeros = 48;
constexpr unsigned full_warp = 0xffffffffu;

__device__ inline int bit_length(uint64_t value) {
    return 64 - __clzll(value);
}

template<class T>
__device__ T warp_sum(T value) {
    for (int offset = 16; offset != 0; offset >>= 1)
        value += __shfl_xor_sync(full_warp, value, offset);
    return value;
}

__device__ inline uint64_t warp_max(uint64_t value) {
    for (int offset = 16; offset != 0; offset >>= 1)
        value = max(value, __shfl_xor_sync(full_warp, value, offset));
    return value;
}

__device__ inline bool is_raw(int code) {
    return (raw_code <= code && code < exp_code) || code == raw64_code;
}

__device__ inline int raw_width(int code) {
    return code == raw64_code ? 64 : code - raw_code;
}

template<class T, class Source>
__global__ void __launch_bounds__(superblock)
plan_stream(Source source, uint8_t *codes, uint32_t *sizes) {
    __shared__ uint32_t block_bits[codes_per_superblock];
    constexpr int type_bits = 8 * sizeof(T);
    const int warp = threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    const uint64_t value = i < source.count ? source(i) : 0;
    const int width = bit_length(warp_max(value));
    uint32_t best = warp_size * width;
    int code = width == 64 ? raw64_code : raw_code + width;

    // Split the sum into high and low parts so the mean cannot overflow.
    const uint64_t mean = warp_sum(value >> 5) + (warp_sum(value & 31ull) >> 5);
    const int center = max(0, bit_length(mean) - 1);
    for (int k = max(0, center - 1); k <= center + 1 && k < type_bits; ++k) {
        const uint64_t zeros = value >> k;
        if (__any_sync(full_warp, zeros > max_rice_zeros))
            continue;
        const uint32_t cost = warp_sum(static_cast<uint32_t>(zeros)) + warp_size * (k + 1);
        if (cost < best) {
            best = cost;
            code = k;
        }
    }

    const uint32_t lengths = warp_sum(static_cast<uint32_t>(bit_length(value)));
    const int exp_center = max(0, static_cast<int>((lengths + 16) >> 5) - 1);
    for (int k = max(0, exp_center - 2); k <= exp_center + 1 && k < type_bits - 2; ++k) {
        const uint64_t shifted = value + (1ull << k);
        if (__any_sync(full_warp, shifted < value))
            continue;
        const uint32_t cost = warp_sum(static_cast<uint32_t>(2 * bit_length(shifted) - 1 - k));
        if (cost < best) {
            best = cost;
            code = exp_code + k;
        }
    }

    if (lane == 0) {
        codes[blockIdx.x * codes_per_superblock + warp] = code;
        block_bits[warp] = best;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t total = warp_sum(block_bits[lane]);
        if (lane == 0)
            sizes[blockIdx.x] = (total + 31) / 32;
    }
}

__device__ inline void write_bits(uint32_t *words, uint32_t pos, uint64_t value, int width) {
    while (width > 0) {
        const int shift = pos & 31;
        const int take = min(32 - shift, width);
        const uint32_t part = value & ((1ull << take) - 1);
        atomicOr(&words[pos / 32], part << shift);
        value >>= take;
        pos += take;
        width -= take;
    }
}

__device__ inline uint64_t read_bits(const uint32_t *words, uint32_t pos, int width) {
    uint64_t value = 0;
    for (int got = 0; got < width;) {
        const int shift = pos & 31;
        const int take = min(32 - shift, width - got);
        const uint64_t part = (words[pos / 32] >> shift) & ((1ull << take) - 1);
        value |= part << got;
        got += take;
        pos += take;
    }
    return value;
}

template<class T, class Source>
__global__ void __launch_bounds__(superblock)
write_stream(Source source, const uint8_t *codes, const uint64_t *offsets, uint32_t *output) {
    constexpr int capacity = superblock * sizeof(T) / sizeof(uint32_t);
    __shared__ uint32_t words[capacity];
    using Scan = cub::BlockScan<unsigned long long, superblock>;
    __shared__ typename Scan::TempStorage scan;
    for (int j = threadIdx.x; j < capacity; j += superblock)
        words[j] = 0;

    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    const int code = codes[blockIdx.x * codes_per_superblock + threadIdx.x / warp_size];
    const uint64_t value = i < source.count ? source(i) : 0;
    uint32_t unary = 0;
    int width;
    uint64_t low = value;
    if (is_raw(code)) {
        width = raw_width(code);
    } else if (code < raw_code) {
        width = code;
        unary = (value >> code) + 1;
    } else {
        const int k = code - exp_code;
        low += 1ull << k;
        width = bit_length(low) - 1;
        unary = width + 1 - k;
    }

    const unsigned long long lengths = (static_cast<unsigned long long>(unary) << 32) | width;
    unsigned long long offset, total;
    Scan(scan).ExclusiveSum(lengths, offset, total);
    __syncthreads();

    if (unary != 0) {
        const uint32_t pos = (offset >> 32) + unary - 1;
        atomicOr(&words[pos / 32], 1u << (pos & 31));
    }
    write_bits(words, static_cast<uint32_t>(total >> 32) + static_cast<uint32_t>(offset), low, width);
    __syncthreads();

    const uint64_t begin = offsets[blockIdx.x];
    const uint32_t size = offsets[blockIdx.x + 1] - begin;
    for (uint32_t j = threadIdx.x; j < size; j += superblock)
        output[begin + j] = words[j];
}

struct StreamView {
    const uint8_t *codes;
    const uint64_t *offsets;
    const uint32_t *words;
};

struct GolombShared {
    uint32_t warp_rank[codes_per_superblock];
    uint32_t terminators;
    uint32_t one_position[superblock];
    cub::BlockScan<uint32_t, superblock>::TempStorage scan;
};

// Each check is block-wide so all threads follow the same synchronization path.
template<class T>
__device__ bool decode_block(StreamView stream, GolombShared &shared, T &value) {
    constexpr int type_bits = 8 * sizeof(T);
    using Scan = cub::BlockScan<uint32_t, superblock>;
    const uint8_t *codes = stream.codes + blockIdx.x * codes_per_superblock;
    const uint64_t offset = stream.offsets[blockIdx.x];
    const uint32_t size = stream.offsets[blockIdx.x + 1] - offset;
    const int warp = threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    const int code = codes[warp];
    const bool raw = is_raw(code);
    if (__syncthreads_or(code > raw64_code || (raw && raw_width(code) > type_bits) ||
                         (code < raw_code && code >= type_bits) ||
                         (exp_code <= code && code < raw64_code && code - exp_code >= type_bits)))
        return false;

    if (warp == 0) {
        const unsigned unary_warps = __ballot_sync(full_warp, !is_raw(codes[lane]));
        shared.warp_rank[lane] = __popc(unary_warps & ((1u << lane) - 1)) * warp_size;
        if (lane == 0)
            shared.terminators = __popc(unary_warps) * warp_size;
    }
    __syncthreads();

    uint32_t found = 0;
    for (uint32_t base = 0; base < size && found < shared.terminators; base += superblock) {
        const uint32_t i = base + threadIdx.x;
        uint32_t word = i < size ? stream.words[offset + i] : 0;
        uint32_t before, total;
        Scan(shared.scan).ExclusiveSum(__popc(word), before, total);
        uint32_t rank = found + before;
        while (word && rank < shared.terminators) {
            shared.one_position[rank++] = i * 32 + __ffs(word) - 1;
            word &= word - 1;
        }
        found += total;
        __syncthreads();
    }
    if (found < shared.terminators)
        return false;

    uint32_t zeros = 0;
    if (!raw) {
        const uint32_t rank = shared.warp_rank[warp] + lane;
        const uint32_t previous = rank ? shared.one_position[rank - 1] : UINT32_MAX;
        zeros = shared.one_position[rank] - previous - 1;
    }
    const bool rice = code < raw_code;
    const uint32_t width = raw ? raw_width(code) : (rice ? code : zeros + code - exp_code);
    if (__syncthreads_or((!raw && !rice && (width > type_bits || width >= 64)) ||
                        (rice && (zeros > max_rice_zeros || zeros > (~T(0) >> code)))))
        return false;

    const uint32_t low_start = shared.terminators ? shared.one_position[shared.terminators - 1] + 1 : 0;
    uint32_t low_offset, low_total;
    Scan(shared.scan).ExclusiveSum(width, low_offset, low_total);
    if ((low_start + low_total + 31) / 32 != size)
        return false;

    const uint64_t low = width ? read_bits(stream.words + offset, low_start + low_offset, width) : 0;
    uint64_t decoded = low;
    if (rice)
        decoded |= static_cast<uint64_t>(zeros) << code;
    else if (!raw)
        decoded = ((1ull << width) | low) - (1ull << (code - exp_code));
    if (__syncthreads_or(decoded > ~T(0)))
        return false;
    value = decoded;
    return true;
}

} // namespace hpz::detail
