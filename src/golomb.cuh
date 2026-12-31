#pragma once

#include "internal.hpp"

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <type_traits>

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

#if __CUDA_ARCH__ >= 800
template<>
__device__ inline uint32_t warp_sum(uint32_t value) {
    return __reduce_add_sync(full_warp, value);
}
#endif

__device__ inline int warp_width(uint64_t value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(full_warp, bit_length(value));
#else
    for (int offset = 16; offset != 0; offset >>= 1)
        value = max(value, __shfl_xor_sync(full_warp, value, offset));
    return bit_length(value);
#endif
}

__device__ inline bool is_raw(int code) {
    return (raw_code <= code && code < exp_code) || code == raw64_code;
}

__device__ inline int raw_width(int code) {
    return code == raw64_code ? 64 : code - raw_code;
}

struct WarpCode {
    int code;
    uint32_t bits;
};

template<class T>
__device__ WarpCode choose_code(uint64_t value, uint32_t count, bool active) {
    constexpr int type_bits = 8 * sizeof(T);
    const int width = warp_width(value);
    if (width == 0)
        return {raw_code, 0};
    uint32_t best = count * width;
    int code = width == 64 ? raw64_code : raw_code + width;

    // A warp of 27-bit values sums exactly in 32 bits. For very wide
    // symbols divide each term first to avoid overflowing a 64-bit sum.
    uint64_t mean;
    if (width <= 27)
        mean = warp_sum(static_cast<uint32_t>(value)) / count;
    else if (count == warp_size)
        mean = width <= 59 ? warp_sum(value) >> 5 :
               warp_sum(value >> 5) + (warp_sum(value & 31ull) >> 5);
    else if (width <= 59)
        mean = warp_sum(value) / count;
    else
        mean = warp_sum(value / count) + warp_sum(value % count) / count;
    const int center = max(0, bit_length(mean) - 1);
    for (int k = max(0, center - 1); k <= center + 1 && k < type_bits; ++k) {
        const uint64_t zeros = value >> k;
        if (__any_sync(full_warp, zeros > max_rice_zeros))
            continue;
        const uint32_t cost = warp_sum(static_cast<uint32_t>(zeros)) + count * (k + 1);
        if (cost < best) {
            best = cost;
            code = k;
        }
    }

    const uint32_t lengths = warp_sum(static_cast<uint32_t>(bit_length(value)));
    const uint32_t mean_length = count == warp_size ? (lengths + 16) >> 5 : (lengths + count / 2) / count;
    const int exp_center = max(0, static_cast<int>(mean_length) - 1);
    for (int k = max(0, exp_center - 2); k <= exp_center + 1 && k < type_bits - 2; ++k) {
        const uint64_t shifted = value + (1ull << k);
        if (__any_sync(full_warp, shifted < value))
            continue;
        const uint32_t cost = warp_sum(active ? static_cast<uint32_t>(2 * bit_length(shifted) - 1 - k) : 0u);
        if (cost < best) {
            best = cost;
            code = exp_code + k;
        }
    }

    return {code, best};
}

template<class T>
__device__ void plan_block(T value, uint32_t values, uint8_t *codes,
                           uint16_t &size, uint32_t *block_bits) {
    const uint32_t warp = threadIdx.x / warp_size;
    const uint32_t lane = threadIdx.x % warp_size;
    const uint32_t begin = warp * warp_size;
    WarpCode choice{raw_code, 0};
    if (begin < values)
        choice = choose_code<T>(value, min(uint32_t(warp_size), values - begin), threadIdx.x < values);
    if (lane == 0) {
        if (begin < values)
            codes[warp] = choice.code;
        block_bits[warp] = choice.bits;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t bits = warp_sum(block_bits[lane]);
        if (lane == 0)
            size = (bits + 31) / 32;
    }
    __syncthreads();
}

template<class T, class Source>
__global__ void __launch_bounds__(superblock)
plan_stream(Source source, uint8_t *codes, uint16_t *sizes) {
    __shared__ uint32_t block_bits[codes_per_superblock];
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    const T value = i < source.count ? source(i) : 0;
    plan_block(value, superblock, codes + blockIdx.x * codes_per_superblock,
               sizes[blockIdx.x], block_bits);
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

template<int Items>
struct WriteScan {
    using Narrow = cub::BlockScan<uint32_t, superblock / Items>;
    using Wide = cub::BlockScan<unsigned long long, superblock / Items>;
    union TempStorage {
        typename Narrow::TempStorage narrow;
        typename Wide::TempStorage wide;
    };
};

template<class T, int Items>
__device__ void write_items(const T (&values)[Items], const int (&codes)[Items],
                            uint32_t size, uint32_t *output, uint32_t *words,
                            typename WriteScan<Items>::TempStorage &scan) {
    if (size == 0)
        return;
    constexpr int block_size = superblock / Items;
    for (uint32_t j = threadIdx.x; j < size; j += block_size)
        words[j] = 0;

    // A narrow slice uses at most 32 low bits and max(49, 33) unary
    // bits per symbol. Neither prefix can carry into the other half.
    static_assert(superblock * (max_rice_zeros + 1) < 65536 && superblock * 33 < 65536);
    constexpr bool narrow = sizeof(T) <= 4;
    using Packed = std::conditional_t<narrow, uint32_t, unsigned long long>;
    constexpr int half = narrow ? 16 : 32;
    constexpr uint32_t mask = narrow ? 0xffffu : 0xffffffffu;
    Packed lengths[Items], offsets[Items], total;
    T lows[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int code = codes[j];
        uint32_t unary = 0;
        int width;
        uint64_t low = values[j];
        if (is_raw(code)) {
            width = raw_width(code);
        } else if (code < raw_code) {
            width = code;
            unary = (low >> code) + 1;
        } else {
            const int k = code - exp_code;
            low += 1ull << k;
            width = bit_length(low) - 1;
            unary = width + 1 - k;
        }
        // Exp-Golomb may carry into bit 32. Drop it only after finding width.
        lows[j] = static_cast<T>(low);
        lengths[j] = (Packed(unary) << half) | width;
    }
    using Scan = cub::BlockScan<Packed, block_size>;
    auto &storage = [&]() -> typename Scan::TempStorage & {
        if constexpr (narrow)
            return scan.narrow;
        else
            return scan.wide;
    }();
    if constexpr (Items == 1)
        Scan(storage).ExclusiveSum(lengths[0], offsets[0], total);
    else
        Scan(storage).ExclusiveSum(lengths, offsets, total);
    __syncthreads();

#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const uint32_t unary = lengths[j] >> half;
        if (unary != 0) {
            const uint32_t pos = (offsets[j] >> half) + unary - 1;
            atomicOr(&words[pos / 32], 1u << (pos & 31));
        }
        const uint32_t pos = (total >> half) + (offsets[j] & mask);
        const uint32_t width = lengths[j] & mask;
        if constexpr (narrow) {
            // At most two destination words. Skip zero contributions.
            const uint32_t low = lows[j] & uint32_t((1ull << width) - 1);
            const uint32_t shift = pos & 31;
            if (low << shift)
                atomicOr(&words[pos / 32], low << shift);
            if (shift && (low >> (32 - shift)))
                atomicOr(&words[pos / 32 + 1], low >> (32 - shift));
        } else {
            write_bits(words, pos, lows[j], width);
        }
    }
    __syncthreads();

    for (uint32_t j = threadIdx.x; j < size; j += block_size)
        output[j] = words[j];
    __syncthreads();
}

template<class T, class Source>
__global__ void __launch_bounds__(superblock)
write_stream(Source source, const uint8_t *codes, const uint64_t *offsets, uint32_t *output) {
    constexpr int capacity = superblock * sizeof(T) / sizeof(uint32_t);
    __shared__ uint32_t words[capacity];
    __shared__ WriteScan<1>::TempStorage scan;
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    const int code = codes[blockIdx.x * codes_per_superblock + threadIdx.x / warp_size];
    const T value = i < source.count ? source(i) : 0;
    const uint64_t begin = offsets[blockIdx.x];
    const uint32_t size = offsets[blockIdx.x + 1] - begin;
    if (size) {
        const T values[1]{value};
        const int codes_for_thread[1]{code};
        write_items(values, codes_for_thread, size, output + begin, words, scan);
    }
}

struct StreamView {
    const uint8_t *codes;
    const uint64_t *offsets;
    const uint32_t *words;
};

template<int BlockSize>
struct GolombDecode {
    using Scan = cub::BlockScan<uint32_t, BlockSize>;
    uint32_t warp_rank[codes_per_superblock];
    uint32_t terminators;
    uint32_t one_position[superblock];
    typename Scan::TempStorage scan;
};

using GolombShared = GolombDecode<superblock>;

// Each check is block-wide so all threads follow the same synchronization path.
template<class T, int Items>
__device__ bool decode_items(StreamView stream, uint32_t code_offset, uint32_t values,
                             GolombDecode<superblock / Items> &shared, T (&result)[Items]) {
    static_assert(warp_size % Items == 0);
    constexpr int type_bits = 8 * sizeof(T);
    constexpr int block_size = superblock / Items;
    using Scan = typename GolombDecode<block_size>::Scan;
    const uint64_t offset = stream.offsets[blockIdx.x];
    const uint32_t size = stream.offsets[blockIdx.x + 1] - offset;
    const uint32_t begin = threadIdx.x * Items;
    const uint32_t warp = begin / warp_size;
    const uint32_t lane = threadIdx.x % warp_size;
    const uint32_t code_count = (values + warp_size - 1) / warp_size;
    const int code = begin < values ? stream.codes[code_offset + warp] : raw_code;
    if (size == 0) {
#pragma unroll
        for (int j = 0; j < Items; ++j)
            result[j] = 0;
        return !__syncthreads_or(code != raw_code);
    }
    const bool raw = is_raw(code);
    if (__syncthreads_or(code > raw64_code || (raw && raw_width(code) > type_bits) ||
                         (code < raw_code && code >= type_bits) ||
                         (exp_code <= code && code < raw64_code && code - exp_code >= type_bits)))
        return false;

    if (threadIdx.x < warp_size) {
        const bool unary = lane < code_count && !is_raw(stream.codes[code_offset + lane]);
        const unsigned unary_warps = __ballot_sync(full_warp, unary);
        shared.warp_rank[lane] = __popc(unary_warps & ((1u << lane) - 1)) * warp_size;
        if (lane == 0) {
            const bool padded_unary = values % warp_size && ((unary_warps >> (code_count - 1)) & 1u);
            shared.terminators = __popc(unary_warps) * warp_size -
                                 (padded_unary ? warp_size - values % warp_size : 0);
        }
    }
    __syncthreads();

    uint32_t found = 0;
    for (uint32_t base = 0; base < size && found < shared.terminators; base += block_size) {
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

    const bool rice = code < raw_code;
    uint32_t zeros[Items]{}, width[Items]{};
    bool invalid = false;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (begin + j < values) {
            if (!raw) {
                const uint32_t rank = shared.warp_rank[warp] + ((begin + j) % warp_size);
                const uint32_t previous = rank ? shared.one_position[rank - 1] : UINT32_MAX;
                zeros[j] = shared.one_position[rank] - previous - 1;
            }
            width[j] = raw ? raw_width(code) : (rice ? code : zeros[j] + code - exp_code);
            invalid |= (!raw && !rice && (width[j] > type_bits || width[j] >= 64)) ||
                       (rice && (zeros[j] > max_rice_zeros || zeros[j] > (~T(0) >> code)));
        }
    }
    if (__syncthreads_or(invalid))
        return false;

    const uint32_t low_start = shared.terminators ? shared.one_position[shared.terminators - 1] + 1 : 0;
    uint32_t low_offset[Items], low_total;
    if constexpr (Items == 1)
        Scan(shared.scan).ExclusiveSum(width[0], low_offset[0], low_total);
    else
        Scan(shared.scan).ExclusiveSum(width, low_offset, low_total);
    if ((low_start + low_total + 31) / 32 != size)
        return false;

#pragma unroll
    for (int j = 0; j < Items; ++j) {
        uint64_t decoded = 0;
        if (begin + j < values) {
            if (width[j])
                decoded = read_bits(stream.words + offset, low_start + low_offset[j], width[j]);
            if (rice)
                decoded |= static_cast<uint64_t>(zeros[j]) << code;
            else if (!raw)
                decoded = ((1ull << width[j]) | decoded) - (1ull << (code - exp_code));
            invalid |= decoded > ~T(0);
        }
        result[j] = decoded;
    }
    return !__syncthreads_or(invalid);
}

template<class T>
__device__ bool decode_block(StreamView stream, GolombShared &shared, T &value) {
    T decoded[1];
    if (!decode_items(stream, blockIdx.x * codes_per_superblock, superblock, shared, decoded))
        return false;
    value = decoded[0];
    return true;
}

} // namespace hpz::detail
