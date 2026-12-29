#pragma once

#include "internal.hpp"

namespace hpz::detail {

struct TokenCode {
    uint16_t bits{};
    uint8_t length{};
};

// A table is small enough for a single CTA. Rank by (frequency, symbol)
// in parallel, then merge sorted leaves and parents in creation order.
static __global__ void build_books(const uint32_t *histogram, TokenCode *books, uint8_t *lengths) {
    __shared__ uint32_t weight[2 * token_symbols];
    __shared__ int parent[2 * token_symbols], symbols[token_symbols], used;
    const int i = threadIdx.x;
    const int base = blockIdx.x * token_symbols;
    const auto *hist = histogram + base;
    auto *lens = lengths + base;
    if (!i)
        used = 0;
    __syncthreads();
    if (i < token_symbols) {
        lens[i] = 0;
        const uint32_t f = hist[i];
        if (f) {
            int rank = 0;
            for (int j = 0; j < token_symbols; ++j)
                rank += hist[j] && (hist[j] < f || (hist[j] == f && j < i));
            symbols[rank] = i;
            weight[rank] = f;
            atomicMax(&used, rank + 1);
        }
    }
    __syncthreads();
    if (i)
        return;

    // Each table has at most max_chunk samples, so sums fit uint32_t.
    int leaf = 0, branch = used;
    for (int p = used; p < 2 * used - 1; ++p) {
        uint32_t sum = 0;
        for (int child = 0; child < 2; ++child) {
            const int node = leaf < used && (branch == p || weight[leaf] <= weight[branch])
                                 ? leaf++ : branch++;
            parent[node] = p;
            sum += weight[node];
        }
        weight[p] = sum;
    }
    int counts[token_code_bits + 1]{};
    int units = 0;
    for (int j = 0; j < used; ++j) {
        int depth = 0;
        for (int node = j; node < 2 * used - 2; node = parent[node])
            ++depth;
        const int len = max(1, min(depth, token_code_bits));
        ++counts[len];
        units += 1 << (token_code_bits - len);
    }
    // Repair the Kraft excess introduced by capping long codes.
    while (units > (1 << token_code_bits)) {
        int len = token_code_bits - 1;
        while (!counts[len])
            --len;
        --counts[len];
        counts[len + 1] += 2;
        --counts[token_code_bits];
        --units;
    }
    int rank = 0;
    for (int len = token_code_bits; len; --len)
        for (int j = 0; j < counts[len]; ++j)
            lens[symbols[rank++]] = len;
    unsigned next[token_code_bits + 1]{};
    for (int len = 1; len <= token_code_bits; ++len)
        next[len] = (next[len - 1] + counts[len - 1]) << 1;
    for (int j = 0; j < token_symbols; ++j) {
        const uint8_t len = lens[j];
        const unsigned bits = len ? __brev(next[len]++) >> (32 - len) : 0;
        books[base + j] = {uint16_t(bits), len};
    }
}

// The exact padded size subsumes the old unpadded lower-bound test.
static __global__ void select_size(uint64_t *words, uint32_t bins, uint64_t budget) {
    if (*words * sizeof(uint32_t) + bins >= budget)
        *words = UINT64_MAX;
}

static __global__ void expand_books(const uint8_t *lengths, uint16_t *lut, uint32_t *error) {
    const auto *lens = lengths + blockIdx.x * token_symbols;
    lut += blockIdx.x * (1u << token_code_bits);
    unsigned counts[token_code_bits + 1]{}, next[token_code_bits + 1]{};
    for (int j = 0; j < token_symbols; ++j) {
        if (lens[j] > token_code_bits) {
            atomicExch(error, 1u);
            return;
        }
        if (lens[j])
            ++counts[lens[j]];
    }
    for (int len = 1; len <= token_code_bits; ++len) {
        next[len] = (next[len - 1] + counts[len - 1]) << 1;
        if (next[len] + counts[len] > (1u << len)) {
            atomicExch(error, 1u);
            return;
        }
    }
    for (int j = 0; j < token_symbols; ++j) {
        const int len = lens[j];
        if (len) {
            const unsigned bits = __brev(next[len]++) >> (32 - len);
            for (unsigned k = bits; k < (1u << token_code_bits); k += 1u << len)
                lut[k] = (len << 8) | j;
        }
    }
}

} // namespace hpz::detail
