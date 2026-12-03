#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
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

class CudaError : public std::runtime_error {
public:
    explicit CudaError(cudaError_t error)
        : std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error)), code(error) {}

    cudaError_t code;
};

inline void cuda_check(cudaError_t error) {
    if (error != cudaSuccess)
        throw CudaError(error);
}

class ExecutionStream {
public:
    explicit ExecutionStream(bool staged = false) : staged_(staged) {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }

    ~ExecutionStream() {
        if (input_)
            cudaFreeAsync(input_, stream_);
        cudaStreamSynchronize(stream_);
        if (input_ready_)
            cudaEventDestroy(input_ready_);
        if (input_staging_)
            cudaFreeHost(input_staging_);
        if (staging_)
            cudaFreeHost(staging_);
        cudaStreamDestroy(stream_);
    }

    ExecutionStream(const ExecutionStream &) = delete;
    ExecutionStream &operator=(const ExecutionStream &) = delete;

    cudaStream_t get() const { return stream_; }
    bool staged() const { return staged_; }

    void *input_buffer(size_t bytes) {
        if (bytes > input_capacity_) {
            if (input_)
                cuda_check(cudaFreeAsync(input_, stream_));
            input_ = nullptr;
            input_capacity_ = 0;
            cuda_check(cudaMallocAsync(&input_, bytes, stream_));
            input_capacity_ = bytes;
        }
        return input_;
    }

    void *input_staging(size_t bytes) {
        if (!input_ready_)
            cuda_check(cudaEventCreateWithFlags(&input_ready_, cudaEventDisableTiming));
        cuda_check(cudaEventSynchronize(input_ready_));
        return reserve_pinned(input_staging_, input_staging_capacity_, bytes);
    }

    void input_copy_queued() { cuda_check(cudaEventRecord(input_ready_, stream_)); }

    void reserve_output(size_t bytes) {
        if (bytes > input_staging_capacity_)
            staging(bytes);
    }

    void *output_staging(size_t bytes) {
        if (bytes <= input_staging_capacity_) {
            cuda_check(cudaEventSynchronize(input_ready_));
            return input_staging_;
        }
        return staging(bytes);
    }

    // Callers synchronize their copy before the staging area is reused.
    void *staging(size_t bytes) {
        return reserve_pinned(staging_, capacity_, bytes);
    }

private:
    static void *reserve_pinned(void *&ptr, size_t &capacity, size_t bytes) {
        if (bytes > capacity) {
            if (ptr)
                cuda_check(cudaFreeHost(ptr));
            ptr = nullptr;
            capacity = 0;
            cuda_check(cudaMallocHost(&ptr, bytes));
            capacity = bytes;
        }
        return ptr;
    }

    cudaStream_t stream_{};
    bool staged_;
    void *input_ = nullptr;
    size_t input_capacity_ = 0;
    void *input_staging_ = nullptr;
    size_t input_staging_capacity_ = 0;
    cudaEvent_t input_ready_ = nullptr;
    void *staging_ = nullptr;
    size_t capacity_ = 0;
};

inline thread_local ExecutionStream *execution_stream = nullptr;

class StreamBinding {
public:
    explicit StreamBinding(ExecutionStream &stream) : previous_(execution_stream) { execution_stream = &stream; }
    ~StreamBinding() { execution_stream = previous_; }
    StreamBinding(const StreamBinding &) = delete;
    StreamBinding &operator=(const StreamBinding &) = delete;

private:
    ExecutionStream *previous_;
};

inline cudaStream_t cuda_stream() { return execution_stream ? execution_stream->get() : nullptr; }

inline void cuda_zero(void *device, size_t bytes) {
    cuda_check(cudaMemsetAsync(device, 0, bytes, cuda_stream()));
}

inline void cuda_transfer(void *destination, const void *source, size_t bytes, cudaMemcpyKind direction) {
    if (bytes == 0)
        return;
    if (!execution_stream || !execution_stream->staged() || bytes < 4096) {
        cuda_check(cudaMemcpyAsync(destination, source, bytes, direction, cuda_stream()));
        cuda_check(cudaStreamSynchronize(cuda_stream()));
        return;
    }
    void *staging = execution_stream->staging(bytes);
    if (direction == cudaMemcpyHostToDevice) {
        std::memcpy(staging, source, bytes);
        cuda_check(cudaMemcpyAsync(destination, staging, bytes, direction, cuda_stream()));
        cuda_check(cudaStreamSynchronize(cuda_stream()));
    } else {
        cuda_check(cudaMemcpyAsync(staging, source, bytes, direction, cuda_stream()));
        cuda_check(cudaStreamSynchronize(cuda_stream()));
        std::memcpy(destination, staging, bytes);
    }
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
    explicit DeviceBuffer(size_t count) : stream_(cuda_stream()) {
        if (count) {
            if (stream_)
                cuda_check(cudaMallocAsync(&data_, count * sizeof(T), stream_));
            else
                cuda_check(cudaMalloc(&data_, count * sizeof(T)));
        }
    }

    ~DeviceBuffer() {
        if (data_) {
            if (stream_)
                cudaFreeAsync(data_, stream_);
            else
                cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    T *get() const { return data_; }

    void upload(const T *src, size_t count) const {
        cuda_transfer(data_, src, count * sizeof(T), cudaMemcpyHostToDevice);
    }

    void download(T *dst, size_t count) const {
        cuda_transfer(dst, data_, count * sizeof(T), cudaMemcpyDeviceToHost);
    }

private:
    cudaStream_t stream_;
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
