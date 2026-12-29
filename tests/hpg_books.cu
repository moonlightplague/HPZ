#include "hpg_reference_book.hpp"
#include "../src/hpg/gpu_huffman.cuh"
#include <cstdio>
#include <random>

int main() {
    using namespace hpz::hpg_detail;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    constexpr int tables = 512, count = tables * token_symbols;
    std::vector<uint32_t> h(count);
    std::mt19937 gen(31);
    h[token_symbols + 7] = 9;
    h[token_symbols * 2] = h[token_symbols * 2 + 1] = 1;
    for (int i = 2; i < 40; ++i) {
        const int k = token_symbols * 2 + i;
        h[k] = h[k-1] + h[k-2];
    }
    for (int i = token_symbols * 3; i < count; ++i)
        h[i] = i < token_symbols * 4 ? 1 : gen() % (1 + i/token_symbols % 53);
    auto alloc = [](auto **p, size_t n) { cuda_check(cudaMalloc(p, n * sizeof(**p))); };
    uint8_t *l;
    uint32_t *hist, *error;
    TokenCode *books;
    alloc(&l, count); alloc(&books, count); alloc(&hist, count); alloc(&error, 1);
    cuda_check(cudaMemset(error, 0, 4));
    cuda_check(cudaMemcpy(hist, h.data(), count*4, cudaMemcpyHostToDevice));
    resident::build_books<<<tables, resident::book_threads>>>(hist, l, books, error);
    cuda_check(cudaGetLastError());
    uint32_t e;
    std::vector<uint8_t> got(count);
    std::vector<TokenCode> b(count);
    cuda_check(cudaMemcpy(&e, error, 4, cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(got.data(), l, count, cudaMemcpyDeviceToHost));
    cuda_check(cudaMemcpy(b.data(), books, count*sizeof(TokenCode), cudaMemcpyDeviceToHost));
    cudaFree(hist); cudaFree(books); cudaFree(l); cudaFree(error);
    if (e) return 1;
    for (int i = 0; i < count; i += token_symbols) {
        const auto ref = huffman_lengths(h.data()+i);
        const auto book = canonical_book(ref.data());
        for (int j = 0; j < token_symbols; ++j) {
            if (got[i+j] != ref[j] || b[i+j].bits != book[j].bits || b[i+j].length != book[j].length) {
                std::fprintf(stderr, "Table %d symbol %d mismatch\n", i/token_symbols, j);
                return 1;
            }
        }
    }
    std::printf("%d GPU Huffman tables match the host reference\n", tables);
}
