#pragma once

#include "internal.hpp"

#include <algorithm>
#include <array>
#include <queue>
#include <stdexcept>

namespace hpz::detail {

struct TokenCode {
    uint16_t bits{};
    uint8_t length{};
};

using TokenBook = std::array<TokenCode, token_symbols>;

inline TokenBook canonical_book(const uint8_t *lengths) {
    std::array<unsigned, token_code_bits + 1> counts{}, next{};
    for (int i = 0; i < token_symbols; ++i) {
        if (lengths[i] > token_code_bits)
            throw std::runtime_error("Invalid HPZ file: token code length");
        ++counts[lengths[i]];
    }
    counts[0] = 0;
    for (int bits = 1; bits <= token_code_bits; ++bits) {
        next[bits] = (next[bits - 1] + counts[bits - 1]) << 1;
        if (next[bits] + counts[bits] > (1u << bits))
            throw std::runtime_error("Invalid HPZ file: oversubscribed token table");
    }

    TokenBook book;
    for (int i = 0; i < token_symbols; ++i) {
        const unsigned length = lengths[i];
        unsigned bits = length ? next[length]++ : 0;
        uint16_t reversed = 0;
        for (unsigned j = 0; j < length; ++j) {
            reversed = uint16_t((reversed << 1) | (bits & 1));
            bits >>= 1;
        }
        book[i] = {reversed, static_cast<uint8_t>(length)};
    }
    return book;
}

inline std::array<uint8_t, token_symbols> huffman_lengths(const uint32_t *histogram) {
    struct Node {
        uint64_t weight;
        int parent = -1;
    };
    std::vector<Node> nodes;
    nodes.reserve(2 * token_symbols);
    auto lighter = [&](int left, int right) {
        return nodes[left].weight == nodes[right].weight ? left > right :
               nodes[left].weight > nodes[right].weight;
    };
    std::priority_queue<int, std::vector<int>, decltype(lighter)> heap(lighter);
    std::vector<int> symbols;
    for (int i = 0; i < token_symbols; ++i) {
        if (histogram[i]) {
            symbols.push_back(i);
            nodes.push_back({histogram[i]});
            heap.push(static_cast<int>(nodes.size()) - 1);
        }
    }

    std::array<uint8_t, token_symbols> lengths{};
    if (symbols.size() <= 1) {
        if (!symbols.empty())
            lengths[symbols.front()] = 1;
        return lengths;
    }
    while (heap.size() > 1) {
        const int left = heap.top();
        heap.pop();
        const int right = heap.top();
        heap.pop();
        const int parent = static_cast<int>(nodes.size());
        nodes[left].parent = nodes[right].parent = parent;
        nodes.push_back({nodes[left].weight + nodes[right].weight});
        heap.push(parent);
    }

    std::array<int, token_code_bits + 1> counts{};
    int used = 0;
    for (size_t i = 0; i < symbols.size(); ++i) {
        int depth = 0;
        for (int node = nodes[i].parent; node >= 0; node = nodes[node].parent)
            ++depth;
        const int length = std::min(depth, token_code_bits);
        ++counts[length];
        used += 1 << (token_code_bits - length);
    }

    // Split a shorter branch and discard one longest leaf to repair each
    // excess Kraft unit introduced by the length cap.
    while (used > (1 << token_code_bits)) {
        int bits = token_code_bits - 1;
        while (!counts[bits])
            --bits;
        --counts[bits];
        counts[bits + 1] += 2;
        --counts[token_code_bits];
        --used;
    }
    std::sort(symbols.begin(), symbols.end(), [&](int a, int b) {
        return histogram[a] == histogram[b] ? a < b : histogram[a] < histogram[b];
    });
    size_t i = 0;
    for (int bits = token_code_bits; bits > 0; --bits) {
        for (int n = 0; n < counts[bits]; ++n)
            lengths[symbols[i++]] = bits;
    }
    return lengths;
}

} // namespace hpz::detail
