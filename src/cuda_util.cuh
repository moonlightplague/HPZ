#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace hpz::detail {

template<class T>
struct Axes {
    T *data[3];
};

template<class T>
struct Channels {
    T *data[6]{};

    __host__ __device__ Axes<T> group(int first) const {
        return {{data[first], data[first + 1], data[first + 2]}};
    }
};

constexpr int threads = 256;

inline int grid_size(uint32_t n) {
    const uint32_t blocks = (n + threads - 1) / threads;
    return blocks < 2048 ? blocks : 2048;
}

inline void cuda_check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error));
}

class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        cuda_check(cudaGetDevice(&previous_));
        cuda_check(cudaSetDevice(device));
    }

    ~DeviceGuard() { cudaSetDevice(previous_); }
    DeviceGuard(const DeviceGuard &) = delete;
    DeviceGuard &operator=(const DeviceGuard &) = delete;

private:
    int previous_;
};

template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) {
        if (count)
            cuda_check(cudaMalloc(&data_, count * sizeof(T)));
    }

    ~DeviceBuffer() {
        if (data_)
            cudaFree(data_);
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *get() const { return data_; }

    void upload(const T *src, size_t count) const {
        if (count)
            cuda_check(cudaMemcpy(data_, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(T *dst, size_t count) const {
        if (count)
            cuda_check(cudaMemcpy(dst, data_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

private:
    T *data_ = nullptr;
};

template<class Operation>
void with_cub_storage(Operation op) {
    size_t bytes = 0;
    cuda_check(op(nullptr, bytes));
    DeviceBuffer<uint8_t> storage(bytes);
    cuda_check(op(storage.get(), bytes));
}

} // namespace hpz::detail
