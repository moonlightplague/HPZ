#pragma once

#include "codec_stream.cuh"
#include "token_codes.hpp"

#include <cub/block/block_reduce.cuh>

#include <limits>

namespace hpz::hpg_detail {

struct Token {
    uint32_t symbol, raw_bits;
};

__device__ inline Token split_token(uint64_t value) {
    if (value < 4)
        return {static_cast<uint32_t>(value), 0};
    const uint32_t raw_bits = bit_length(value) - 3;
    return {4 + 4 * raw_bits + static_cast<uint32_t>((value >> raw_bits) & 3), raw_bits};
}

template<class Values>
struct TokenInput {
    Values values;
    uint32_t n;
    const uint16_t *slice_sizes;
    const uint8_t *contexts;

    __device__ uint32_t size(uint32_t slice) const {
        return slice_sizes ? slice_sizes[slice] : min(uint32_t(superblock), n - slice * superblock);
    }
};

constexpr int token_threads = 256;
constexpr int token_items = superblock / token_threads;

template<class Values>
__device__ TokenCode select_token_code(TokenInput<Values> input, const TokenCode *book,
                                        uint32_t i, Token token) {
    const uint32_t context = input.contexts ? input.contexts[i] : 0;
    return book[context * token_symbols + token.symbol];
}

template<class Values>
__global__ void plan_token_slices(TokenInput<Values> input, const TokenCode *book, uint16_t *sizes) {
    using Reduce = cub::BlockReduce<uint32_t, token_threads>;
    __shared__ typename Reduce::TempStorage scratch;
    const uint32_t slice = blockIdx.x;
    const uint32_t valid = input.size(slice);
    uint32_t bits = 0;
#pragma unroll
    for (int j = 0; j < token_items; ++j) {
        const uint32_t item = threadIdx.x * token_items + j;
        if (item < valid) {
            const uint32_t i = slice * superblock + item;
            const Token token = split_token(input.values(i));
            bits += select_token_code(input, book, i, token).length + token.raw_bits;
        }
    }
    bits = Reduce(scratch).Sum(bits);
    if (threadIdx.x == 0)
        sizes[slice] = (bits + 31) / 32;
}

template<class Values>
__device__ __forceinline__ void write_token_slices_body(TokenInput<Values> input, const TokenCode *book,
                                    const uint64_t *offsets, uint32_t *payload) {
    constexpr int capacity = superblock * (64 + token_code_bits) / 32;
    using Scan = cub::BlockScan<uint32_t, token_threads>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ uint32_t words[capacity];
    const uint32_t slice = blockIdx.x;
    const uint64_t start = offsets[slice];
    const uint32_t size = offsets[slice + 1] - start;
    const uint32_t valid = input.size(slice);
    for (uint32_t i = threadIdx.x; i < size; i += token_threads)
        words[i] = 0;

    TokenCode codes[token_items];
    uint64_t values[token_items];
    uint32_t lengths[token_items]{}, raw[token_items]{}, positions[token_items];
#pragma unroll
    for (int j = 0; j < token_items; ++j) {
        const uint32_t item = threadIdx.x * token_items + j;
        if (item < valid) {
            const uint32_t i = slice * superblock + item;
            values[j] = input.values(i);
            const Token token = split_token(values[j]);
            codes[j] = select_token_code(input, book, i, token);
            raw[j] = token.raw_bits;
            lengths[j] = codes[j].length + raw[j];
        }
    }
    Scan(scratch).ExclusiveSum(lengths, positions);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < token_items; ++j) {
        if (lengths[j]) {
            write_bits(words, positions[j], codes[j].bits, codes[j].length);
            write_bits(words, positions[j] + codes[j].length, values[j], raw[j]);
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < size; i += token_threads)
        payload[start + i] = words[i];
}

constexpr uint32_t token_lut_size = 1u << token_code_bits;

template<class T>
__device__ __forceinline__ void decode_token_slices_body(const uint16_t *lookups, uint32_t tables, bool stage,
                                     const uint64_t *offsets, const uint32_t *words,
                                     uint32_t n, const uint16_t *sizes,
                                     const uint8_t *contexts, T *output, uint32_t *error) {
    extern __shared__ uint16_t cache[];
    if (stage) {
        for (uint32_t i = threadIdx.x; i < tables * token_lut_size; i += blockDim.x)
            cache[i] = lookups[i];
        __syncthreads();
        lookups = cache;
    }

    const uint32_t slice = blockIdx.x * blockDim.x + threadIdx.x;
    if (slice >= (n + superblock - 1) / superblock)
        return;
    const uint32_t valid = sizes ? sizes[slice] : min(uint32_t(superblock), n - slice * superblock);
    const uint64_t offset = offsets[slice];
    const uint32_t bits = (offsets[slice + 1] - offset) * 32;
    const uint32_t base = slice * superblock;
    uint32_t position = 0;
    for (uint32_t j = 0; j < valid; ++j) {
        const uint32_t table = contexts ? contexts[base + j] : 0;
        if (table >= tables || position >= bits) {
            atomicExch(error, 1u);
            return;
        }
        const uint32_t prefix = read_bits(words + offset, position, min(uint32_t(token_code_bits), bits - position));
        const uint16_t entry = lookups[table * token_lut_size + prefix];
        const uint32_t length = entry >> 8;
        const uint32_t token = entry & 0xff;
        const uint32_t raw = token >= 4 ? (token - 4) / 4 : 0;
        if (!length || length + raw > bits - position) {
            atomicExch(error, 1u);
            return;
        }
        position += length;
        uint64_t value = token;
        if (token >= 4) {
            value = uint64_t(4 | ((token - 4) & 3u)) << raw;
            if (raw)
                value |= read_bits(words + offset, position, raw);
            position += raw;
        }
        if (value > ~T(0)) {
            atomicExch(error, 1u);
            return;
        }
        output[base + j] = static_cast<T>(value);
    }
    if (bits - position >= 32 ||
        (position != bits && read_bits(words + offset, position, bits - position) != 0))
        atomicExch(error, 1u);
}

} // namespace hpz::hpg_detail
