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

    const auto packed = stream.allocate_packed(code_count, blocks, words);
    cuda_check(cudaMemcpyAsync(packed.codes, codes.get(), code_count, cudaMemcpyDeviceToDevice, cuda_stream()));
    cuda_check(cudaMemcpyAsync(packed.sizes, sizes.get(), blocks * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, cuda_stream()));
    write_stream<T><<<blocks, superblock, 0, cuda_stream()>>>(source, codes.get(), offsets.get(), packed.words);
    cuda_check(cudaGetLastError());
    return stream;
}

template<class T>
std::vector<uint64_t> offsets(const std::vector<T> &sizes) {
    std::vector<uint64_t> result(sizes.size() + 1);
    for (size_t i = 0; i < sizes.size(); ++i)
        result[i + 1] = result[i] + sizes[i];
    return result;
}

class UploadedStream {
public:
    explicit UploadedStream(const Stream &stream)
        : codes_(stream.codes.size()), offsets_(stream.sizes.size() + 1), words_(stream.word_count) {
        const auto word_offsets = offsets(stream.sizes);
        codes_.upload(stream.codes.data(), stream.codes.size());
        offsets_.upload(word_offsets.data(), word_offsets.size());
        stream.upload_words(words_.get());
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
