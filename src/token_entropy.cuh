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
        stream.code_count() + stream.word_count * sizeof(uint32_t) : budget;

    // A prepared histogram was counted by the producer of the values.
    DeviceBuffer<uint32_t> histogram(prepared_histogram ? 0 : bins);
    if (!prepared_histogram) {
        cuda_zero(histogram.get(), bins * sizeof(uint32_t));
        token_histogram<Tables><<<grid_size(input.n), threads, 0, cuda_stream()>>>(input, histogram.get());
        cuda_check(cudaGetLastError());
        prepared_histogram = &histogram;
    }
    const uint32_t blocks = superblocks(input.n);
    DeviceBuffer<TokenCode> device_book(bins);
    DeviceBuffer<uint8_t> lengths(bins);
    build_books<<<Tables, 256, 0, cuda_stream()>>>(prepared_histogram->get(), device_book.get(), lengths.get());
    cuda_check(cudaGetLastError());
    DeviceBuffer<uint16_t> sizes(blocks + 1);
    DeviceBuffer<uint64_t> offsets(blocks + 1);
    plan_token_slices<<<blocks, token_threads, 0, cuda_stream()>>>(input, device_book.get(), sizes.get());
    cuda_check(cudaGetLastError());
    cuda_zero(sizes.get() + blocks, sizeof(uint16_t));
    auto word_counts = thrust::make_transform_iterator(sizes.get(), WordCount{});
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, word_counts, offsets.get(), blocks + 1, cuda_stream());
    });
    select_size<<<1, 1, 0, cuda_stream()>>>(offsets.get() + blocks, bins, golomb_bytes);
    cuda_check(cudaGetLastError());
    uint64_t words;
    cuda_transfer(&words, offsets.get() + blocks, sizeof(words), cudaMemcpyDeviceToHost);
    if (words == UINT64_MAX)
        return;

    const auto packed = stream.allocate_packed(bins, blocks, words);
    cuda_check(cudaMemcpyAsync(packed.codes, lengths.get(), bins, cudaMemcpyDeviceToDevice, cuda_stream()));
    cuda_check(cudaMemcpyAsync(packed.sizes, sizes.get(), blocks * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, cuda_stream()));
    write_token_slices<<<blocks, token_threads, 0, cuda_stream()>>>(input, device_book.get(),
                                                                  offsets.get(), packed.words);
    cuda_check(cudaGetLastError());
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
                         const uint8_t *contexts, T *output, uint32_t *error) {
    if (stream.codes.size() != size_t(tables) * token_symbols)
        throw std::runtime_error("Invalid HPZ file: token table length");
    const size_t entries = size_t(tables) * token_lut_size;
    DeviceBuffer<uint16_t> device_lut(entries);
    DeviceBuffer<uint8_t> lengths(stream.codes.size());
    lengths.upload(stream.codes.data(), stream.codes.size());
    cuda_zero(device_lut.get(), entries * sizeof(uint16_t));
    expand_books<<<tables, 1, 0, cuda_stream()>>>(lengths.get(), device_lut.get(), error);
    cuda_check(cudaGetLastError());
    DeviceBuffer<uint64_t> device_offsets(stream.sizes.size() + 1);
    DeviceBuffer<uint32_t> device_words(stream.word_count);
    const auto word_offsets = offsets(stream.sizes);
    device_offsets.upload(word_offsets.data(), word_offsets.size());
    stream.upload_words(device_words.get());

    int device, limit;
    cuda_check(cudaGetDevice(&device));
    cuda_check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const int bytes = entries * sizeof(uint16_t);
    const bool stage = bytes <= limit;
    if (stage && bytes > 48 * 1024)
        cuda_check(cudaFuncSetAttribute(decode_token_slices<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    constexpr int threads = 128;
    const uint32_t blocks = (superblocks(n) + threads - 1) / threads;
    decode_token_slices<<<blocks, threads, stage ? bytes : 0, cuda_stream()>>>(
        device_lut.get(), tables, stage, device_offsets.get(), device_words.get(), n, sizes, contexts, output, error);
    cuda_check(cudaGetLastError());
}

} // namespace hpz::detail
