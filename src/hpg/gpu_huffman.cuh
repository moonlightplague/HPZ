#pragma once
#include "token_codes.hpp"
#include <cub/block/block_radix_sort.cuh>

namespace hpz::hpg_detail::resident {

// The same ordering as token_codes.hpp. Each context has its own CTA. A
// sorted queue of leaves and a FIFO of parents replace the host priority queue.
// For equal weights leaves precede parents, then lower node IDs win.
constexpr int book_threads = 256;
static_assert(token_symbols <= book_threads);
constexpr int lut_entries = 1 << token_code_bits;

__device__ inline int take_min(const uint64_t *weight, int leaves, int made,
                               int &leaf, int &parent) {
    if (leaf < leaves && (parent == made || weight[leaf] <= weight[parent]))
        return leaf++;
    return parent++;
}

__device__ inline void make_lengths(const uint32_t *hist, uint8_t *lengths) {
    using Sort = cub::BlockRadixSort<uint64_t, book_threads, 1>;
    __shared__ typename Sort::TempStorage sort;
    __shared__ uint64_t weights[2 * book_threads];
    __shared__ uint16_t parent[2 * book_threads], symbol[book_threads];
    __shared__ int depth[2 * book_threads];
    const int i = threadIdx.x;
    const unsigned count = i < token_symbols ? hist[i] : 0;
    uint64_t key[1] = {count ? (uint64_t(count) << 8) | unsigned(i) : UINT64_MAX};
    Sort(sort).Sort(key);
    weights[i] = key[0] >> 8;
    symbol[i] = key[0] & 255;
    if (i < token_symbols) lengths[i] = 0;
    __syncthreads();
    if (i == 0) {
        int leaves = 0;
        while (leaves < token_symbols && symbol[leaves] < token_symbols) ++leaves;
        if (leaves == 1) lengths[symbol[0]] = 1;
        if (leaves > 1) {
            int head = 0, merged = leaves;
            const int root = 2 * leaves - 2;
            for (int j = leaves; j <= root; ++j) {
                const int a = take_min(weights, leaves, j, head, merged);
                const int b = take_min(weights, leaves, j, head, merged);
                weights[j] = weights[a] + weights[b];
                parent[a] = parent[b] = j;
            }
            int counts[token_code_bits + 1]{};
            int used = 0;
            depth[root] = 0;
            for (int j = root - 1; j >= 0; --j) {
                depth[j] = depth[parent[j]] + 1;
                if (j < leaves) {
                    const int bits = min(depth[j], token_code_bits);
                    ++counts[bits];
                    used += 1 << (token_code_bits - bits);
                }
            }
            // Repair oversubscription after limiting depth to 12 bits.
            while (used > lut_entries) {
                int b = token_code_bits - 1;
                while (!counts[b]) --b;
                --counts[b];
                counts[b + 1] += 2;
                --counts[token_code_bits];
                --used;
            }
            int rank = 0;
            for (int b = token_code_bits; b; --b)
                for (int j = 0; j < counts[b]; ++j) lengths[symbol[rank++]] = b;
        }
    }
    __syncthreads();
}

// Reconstruct a canonical LSB-first book in symbol order. On decode also
// check Kraft's inequality before any LUT entry is written.
__device__ inline void canonical(const uint8_t *lengths, TokenCode *book, uint16_t *lut,
                                 uint32_t *error) {
    __shared__ TokenCode codes[token_symbols];
    __shared__ int invalid;
    if (!threadIdx.x) {
        invalid = 0;
        int counts[token_code_bits + 1]{}, next[token_code_bits + 1]{};
        for (int i = 0; i < token_symbols; ++i) {
            int n = lengths[i];
            if (n > token_code_bits) invalid = 1;
            else if (n) ++counts[n];
        }
        for (int n = 1; n <= token_code_bits; ++n) {
            next[n] = (next[n - 1] + counts[n - 1]) << 1;
            if (next[n] + counts[n] > (1 << n)) invalid = 1;
        }
        if (invalid) atomicExch(error, 1u);
        else for (int i = 0; i < token_symbols; ++i) {
            const uint8_t n = lengths[i];
            const unsigned bits = n ? __brev(next[n]++) >> (32 - n) : 0;
            codes[i] = {uint16_t(bits), n};
        }
    }
    __syncthreads();
    const unsigned i = threadIdx.x;
    if (invalid || i >= token_symbols) return;
    const auto c = codes[i];
    if (book) book[i] = c;
    if (lut && c.length) {
        for (unsigned j = c.bits; j < lut_entries; j += 1u << c.length)
            lut[j] = uint16_t((c.length << 8) | i);
    }
}

static __global__ void build_books(const uint32_t *histograms, uint8_t *lengths,
                                   TokenCode *books, uint32_t *error) {
    const unsigned base = blockIdx.x * token_symbols;
    __shared__ uint8_t local[token_symbols];
    make_lengths(histograms + base, local);
    if (threadIdx.x < token_symbols) lengths[base + threadIdx.x] = local[threadIdx.x];
    canonical(local, books + base, nullptr, error);
}

} // namespace hpz::hpg_detail::resident
