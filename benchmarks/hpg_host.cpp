// Host end-to-end comparison of the HPG1 API. Compile without
// HPZ_USE_HOST_API against the original device API, or with it against the
// integrated host wrapper. Both paths include upload, encoding and download.
#include "hpz/gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

template<class T>
struct DeviceBuffer {
    T *data{};
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

std::vector<float> read_first(const std::string &path, size_t count) {
    std::vector<float> result(count);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(result.data()), count * sizeof(float)))
        throw std::runtime_error("Cannot read " + path);
    return result;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

#ifndef HPZ_USE_HOST_API
std::vector<uint8_t> encode_with_transfers(const hpz::Fields &input, hpz::gpu::Shape shape,
                                           double relative_error, size_t capacity) {
    const size_t n = shape.n;
    const size_t stride = (n + 3) & ~size_t(3);
    DeviceBuffer<float> device_input(shape.fields * stride);
    DeviceBuffer<uint8_t> device_archive(capacity);
    DeviceBuffer<hpz::gpu::Result> result(1);
    const float *columns[] = {input.x, input.y, input.z, input.vx, input.vy, input.vz};
    for (uint32_t axis = 0; axis < shape.fields; ++axis)
        check(cudaMemcpy(device_input.data + axis * stride, columns[axis], n * sizeof(float),
                         cudaMemcpyHostToDevice));
    hpz::Fields on_device{device_input.data, device_input.data + stride,
                          device_input.data + 2 * stride, device_input.data + 3 * stride,
                          device_input.data + 4 * stride, device_input.data + 5 * stride, n};
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    hpz::gpu::compress_async(on_device, shape, relative_error, device_archive.data,
                             capacity, result.data, stream);
    hpz::gpu::Result status{};
    check(cudaMemcpyAsync(&status, result.data, sizeof(status),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (status.status != hpz::gpu::success)
        throw std::runtime_error("HPG1 encoding failed");
    std::vector<uint8_t> archive(status.bytes);
    check(cudaMemcpyAsync(archive.data(), device_archive.data, archive.size(),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));
    return archive;
}
#endif

} // namespace

int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::invalid_argument("usage: hpg_host DATASET RELATIVE_ERROR PARTICLES REPEATS");
    const std::string directory = argv[1];
    const double relative_error = std::stod(argv[2]);
    const size_t n = std::stoull(argv[3]);
    const int repeats = std::stoi(argv[4]);
    if (!n || repeats < 1)
        throw std::invalid_argument("Positive particle and repeat counts are required");

    const char *names[] = {"xx.f32", "yy.f32", "zz.f32", "vx.f32", "vy.f32", "vz.f32"};
    std::vector<float> host[6];
    for (int axis = 0; axis < 6; ++axis)
        host[axis] = read_first(directory + "/" + names[axis], n);
    hpz::Fields input{host[0].data(), host[1].data(), host[2].data(),
                      host[3].data(), host[4].data(), host[5].data(), n};
    const hpz::gpu::Shape shape{n, 6};
    const size_t capacity = hpz::gpu::capacity(shape);
    std::vector<double> compression, decompression;
    size_t bytes = 0;
    for (int sample = -2; sample < repeats; ++sample) {
        const auto begin = std::chrono::steady_clock::now();
#ifdef HPZ_USE_HOST_API
        const auto archive = hpz::gpu::compress_host(input, shape, relative_error);
        bytes = archive.bytes.size();
#else
        const auto archive = encode_with_transfers(input, shape, relative_error, capacity);
        bytes = archive.size();
#endif
        const auto end = std::chrono::steady_clock::now();
        if (sample >= 0)
            compression.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
    }
    const double ms = median(compression);
    std::printf("n=%zu bytes=%zu host_compress_ms=%.5f host_compress_GBs=%.5f\n", n, bytes, ms,
                double(n) * 6 * sizeof(float) / (ms * 1e6));
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
