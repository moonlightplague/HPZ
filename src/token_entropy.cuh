#pragma once

#include "codec_stream.cuh"
#include "token_codes.hpp"

#include <cub/block/block_reduce.cuh>

#include <limits>

namespace hpz::detail {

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

template<int Tables, class Values>
__global__ void token_histogram(TokenInput<Values> input, uint32_t *histogram) {
    constexpr int bins = Tables * token_symbols;
    __shared__ uint32_t counts[bins];
    for (int bin = threadIdx.x; bin < bins; bin += blockDim.x)
        counts[bin] = 0;
    __syncthreads();

    for (uint32_t base = blockIdx.x * blockDim.x; base < input.n; base += blockDim.x * gridDim.x) {
        const uint32_t i = base + threadIdx.x;
        const bool active = i < input.n && i % superblock < input.size(i / superblock);
        const unsigned mask = __ballot_sync(full_warp, active);
        if (!active)
            continue;
        const unsigned context = Tables == 1 ? 0 : input.contexts[i];
        const unsigned bin = context * token_symbols + split_token(input.values(i)).symbol;
#if __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(mask, bin);
        if ((threadIdx.x % warp_size) == __ffs(peers) - 1)
            atomicAdd(counts + bin, __popc(peers));
#else
        atomicAdd(counts + bin, 1u);
#endif
    }
    __syncthreads();

    for (int bin = threadIdx.x; bin < bins; bin += blockDim.x) {
        if (counts[bin])
            atomicAdd(histogram + bin, counts[bin]);
    }
}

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
__global__ void write_token_slices(TokenInput<Values> input, const TokenCode *book,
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

// A finite budget is the planned Golomb size of a stream that has not been written yet.
template<int Tables, class Values>
void try_token_stream(Stream &stream, TokenInput<Values> input, uint64_t budget = UINT64_MAX,
                      const DeviceBuffer<uint32_t> *prepared_histogram = nullptr) {
    constexpr int bins = Tables * token_symbols;
    const uint64_t golomb_bytes = budget == UINT64_MAX ?
        stream.codes.size() + stream.word_count * sizeof(uint32_t) : budget;
    if (golomb_bytes <= bins)
        return;

    const bool defer_sizes = prepared_histogram != nullptr;
    // A prepared histogram was counted by the producer of the values.
    DeviceBuffer<uint32_t> histogram(prepared_histogram ? 0 : bins);
    if (!prepared_histogram) {
        cuda_zero(histogram.get(), bins * sizeof(uint32_t));
        token_histogram<Tables><<<grid_size(input.n), threads, 0, cuda_stream()>>>(input, histogram.get());
        cuda_check(cudaGetLastError());
        prepared_histogram = &histogram;
    }
    std::array<uint32_t, bins> counts{};
    prepared_histogram->download(counts.data(), bins);

    std::vector<uint8_t> lengths;
    std::vector<TokenCode> book;
    lengths.reserve(bins);
    book.reserve(bins);
    uint64_t bit_total = 0;
    for (int table = 0; table < Tables; ++table) {
        const uint32_t *hist = counts.data() + table * token_symbols;
        const auto table_lengths = huffman_lengths(hist);
        for (int symbol = 0; symbol < token_symbols; ++symbol) {
            const uint32_t raw = symbol >= 4 ? (symbol - 4) / 4 : 0;
            bit_total += uint64_t(hist[symbol]) * (table_lengths[symbol] + raw);
        }
        const auto table_book = canonical_book(table_lengths.data());
        lengths.insert(lengths.end(), table_lengths.begin(), table_lengths.end());
        book.insert(book.end(), table_book.begin(), table_book.end());
    }
    if ((bit_total + 7) / 8 + bins >= golomb_bytes)
        return;

    const uint32_t blocks = superblocks(input.n);
    DeviceBuffer<TokenCode> device_book(bins);
    uint64_t words;
    CopyBatch codebook;
    codebook.copy(device_book.get(), book.data(), bins * sizeof(TokenCode), cudaMemcpyHostToDevice);
    auto sizes = std::make_unique<DeviceBuffer<uint16_t>>(blocks + 1);
    DeviceBuffer<uint64_t> offsets(blocks + 1);
    plan_token_slices<<<blocks, token_threads, 0, cuda_stream()>>>(input, device_book.get(), sizes->get());
    cuda_check(cudaGetLastError());
    cuda_zero(sizes->get() + blocks, sizeof(uint16_t));
    auto word_counts = thrust::make_transform_iterator(sizes->get(), WordCount{});
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, word_counts, offsets.get(), blocks + 1, cuda_stream());
    });
    codebook.copy(&words, offsets.get() + blocks, sizeof(words), cudaMemcpyDeviceToHost);
    codebook.finish();
    if (words * sizeof(uint32_t) + bins >= golomb_bytes)
        return;

    uint32_t *payload = stream.allocate_words(words);
    write_token_slices<<<blocks, token_threads, 0, cuda_stream()>>>(input, device_book.get(),
                                                                  offsets.get(), payload);
    cuda_check(cudaGetLastError());
    stream.codes = std::move(lengths);
    if (defer_sizes) {
        // Gap encoding already knows the number of slices. Leave the
        // table with the payload until its final archive offset is known.
        stream.token_sizes = std::move(sizes);
        stream.token_blocks = blocks;
    } else {
        stream.sizes.resize(blocks);
        sizes->download(stream.sizes.data(), blocks);
    }
    stream.token = true;
}

constexpr uint32_t token_lut_size = 1u << token_code_bits;

template<class T>
__global__ void decode_token_slices(const uint16_t *lookups, uint32_t tables, bool stage,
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

template<class T>
void decode_token_stream(const Stream &stream, uint32_t n, uint32_t tables, const uint16_t *sizes,
                         const uint8_t *contexts, T *output, uint32_t *error, DecodeUploads &uploads) {
    if (stream.codes.size() != size_t(tables) * token_symbols)
        throw std::runtime_error("Invalid HPZ file: token table length");
    auto &lookups = uploads.lookup(size_t(tables) * token_lut_size);
    for (uint32_t table = 0; table < tables; ++table) {
        const auto book = canonical_book(stream.codes.data() + table * token_symbols);
        for (int token = 0; token < token_symbols; ++token) {
            const TokenCode code = book[token];
            if (!code.length)
                continue;
            const uint16_t entry = (uint16_t(code.length) << 8) | token;
            for (uint32_t key = code.bits; key < token_lut_size; key += 1u << code.length)
                lookups[table * token_lut_size + key] = entry;
        }
    }

    DeviceBuffer<uint16_t> device_lut(lookups.size());
    DeviceBuffer<uint64_t> device_offsets(stream.sizes.size() + 1);
    DeviceBuffer<uint32_t> device_words(stream.word_count);
    uploads.copy(device_lut.get(), lookups.data(), lookups.size() * sizeof(uint16_t));
    uploads.upload_offsets(device_offsets.get(), stream);
    uploads.copy(device_words.get(), stream.file_words, stream.word_count * sizeof(uint32_t));

    int device, limit;
    cuda_check(cudaGetDevice(&device));
    cuda_check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const int bytes = lookups.size() * sizeof(uint16_t);
    const bool stage = bytes <= limit;
    if (stage && bytes > 48 * 1024)
        cuda_check(cudaFuncSetAttribute(decode_token_slices<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    // Nine gap contexts need 72 KiB per block, so one block resides per SM.
    // Twice the threads per block halves LUT staging and doubles active warps.
    constexpr int threads = 256;
    const uint32_t blocks = (superblocks(n) + threads - 1) / threads;
    decode_token_slices<<<blocks, threads, stage ? bytes : 0, cuda_stream()>>>(
        device_lut.get(), tables, stage, device_offsets.get(), device_words.get(), n, sizes, contexts, output, error);
    cuda_check(cudaGetLastError());
}

} // namespace hpz::detail
