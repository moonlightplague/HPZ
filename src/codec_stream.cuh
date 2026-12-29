#pragma once

#include "cuda_util.cuh"
#include "golomb.cuh"

#include <cub/device/device_scan.cuh>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <type_traits>

namespace hpz::detail {

struct WordCount {
    __host__ __device__ uint64_t operator()(uint32_t count) const { return count; }
};

template<class T, class Source, class Select = std::nullptr_t>
Stream encode_stream(Source source, Select select = nullptr) {
    if (!source.count)
        return {};
    const uint32_t blocks = superblocks(source.count);
    Stream stream;
    const size_t code_count = size_t(blocks) * codes_per_superblock;
    DeviceBuffer<uint8_t> codes(code_count);
    DeviceBuffer<uint16_t> sizes(blocks + 1);
    DeviceBuffer<uint64_t> offsets(blocks + 1);

    plan_stream<T><<<blocks, superblock, 0, cuda_stream()>>>(source, codes.get(), sizes.get());
    cuda_check(cudaGetLastError());
    cuda_zero(sizes.get() + blocks, sizeof(uint16_t));
    auto word_counts = thrust::make_transform_iterator(sizes.get(), WordCount{});
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, word_counts, offsets.get(), blocks + 1, cuda_stream());
    });

    uint64_t words;
    cuda_transfer(&words, offsets.get() + blocks, sizeof(words), cudaMemcpyDeviceToHost);
    // Compare against the complete planned Golomb payload and selectors.
    // Both formats have the same size-table overhead.
    if constexpr (!std::is_same_v<Select, std::nullptr_t>) {
        select(stream, code_count + words * sizeof(uint32_t));
        if (stream.token)
            return stream;
    }

    stream.codes.resize(code_count);
    stream.sizes.resize(blocks);
    uint32_t *payload = stream.allocate_words(words);
    write_stream<T><<<blocks, superblock, 0, cuda_stream()>>>(source, codes.get(), offsets.get(), payload);
    cuda_check(cudaGetLastError());
    codes.download(stream.codes.data(), stream.codes.size());
    sizes.download(stream.sizes.data(), blocks);
    return stream;
}

template<class T>
std::vector<uint64_t> offsets(const std::vector<T> &sizes) {
    std::vector<uint64_t> result(sizes.size() + 1);
    for (size_t i = 0; i < sizes.size(); ++i)
        result[i + 1] = result[i] + sizes[i];
    return result;
}

// Keep offsets and token lookup tables alive through this stage. Read the
// decoder status on the same stream, so no separate upload fence is needed.
class DecodeUploads {
public:
    void upload_offsets(uint64_t *dst, const Stream &stream) {
        tables_.push_back(offsets(stream.sizes));
        const auto &table = tables_.back();
        copy(dst, table.data(), table.size() * sizeof(uint64_t));
    }
    void copy(void *dst, const void *src, size_t bytes) {
        batch_.copy(dst, src, bytes, cudaMemcpyHostToDevice);
    }
    std::vector<uint16_t> &lookup(size_t count) {
        return lookups_.emplace_back(count);
    }
    void check(const uint32_t *error, const char *message) {
        batch_.copy(&bad_, error, sizeof(bad_), cudaMemcpyDeviceToHost);
        finish();
        if (bad_)
            throw std::runtime_error(message);
    }
    void finish() { batch_.finish(); }

private:
    std::vector<std::vector<uint64_t>> tables_;
    std::vector<std::vector<uint16_t>> lookups_;
    uint32_t bad_{};
    CopyBatch batch_;
};

class UploadedStream {
public:
    explicit UploadedStream(const Stream &stream, DecodeUploads *stage = nullptr)
        : codes_(stream.codes.size()), offsets_(stream.sizes.size() + 1), words_(stream.word_count) {
        DecodeUploads local;
        auto &batch = stage ? *stage : local;
        batch.copy(codes_.get(), stream.codes.data(), stream.codes.size());
        batch.upload_offsets(offsets_.get(), stream);
        batch.copy(words_.get(), stream.file_words, stream.word_count * sizeof(uint32_t));
        if (!stage)
            batch.finish();
    }

    StreamView view() const { return {codes_.get(), offsets_.get(), words_.get()}; }

private:
    DeviceBuffer<uint8_t> codes_;
    DeviceBuffer<uint64_t> offsets_;
    DeviceBuffer<uint32_t> words_;
};

template<class T>
__global__ void __launch_bounds__(superblock)
decode_array_kernel(StreamView stream, uint32_t count, T *output, uint32_t *error) {
    __shared__ GolombShared shared;
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    T value;
    if (!decode_block(stream, shared, value)) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }
    if (i < count)
        output[i] = value;
}

inline void check_decode_error(const DeviceBuffer<uint32_t> &error, const char *message) {
    uint32_t invalid;
    error.download(&invalid, 1);
    if (invalid)
        throw std::runtime_error(message);
}

template<class T>
void decode_array(const Stream &stream, uint32_t count, T *output, uint32_t *error) {
    if (count == 0)
        return;
    const UploadedStream uploaded(stream);
    decode_array_kernel<<<superblocks(count), superblock, 0, cuda_stream()>>>(uploaded.view(), count, output, error);
    cuda_check(cudaGetLastError());
}

} // namespace hpz::detail
