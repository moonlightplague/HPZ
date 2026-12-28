#include "hpz/hpz.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

enum class Memory { Available, Limited, FailAllocation };
Memory memory;
uintptr_t input_begin, input_end;
std::atomic<size_t> uploaded{}, copies{};
std::atomic<bool> fail_next{};

void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

} // namespace

extern "C" cudaError_t __real_cudaMemcpyAsync(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void *dst, const void *src, size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    const auto address = reinterpret_cast<uintptr_t>(src);
    if (kind == cudaMemcpyHostToDevice && address >= input_begin && address < input_end) {
        uploaded += bytes;
        ++copies;
    }
    return __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
}

extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t *available, size_t *total) {
    *total = size_t(1) << 30;
    *available = memory == Memory::Limited ? 0 : *total;
    return cudaSuccess;
}

extern "C" cudaError_t __real_cudaMallocAsync(void **, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMallocAsync(void **ptr, size_t bytes, cudaStream_t stream) {
    if (fail_next.exchange(false))
        return cudaErrorMemoryAllocation;
    return __real_cudaMallocAsync(ptr, bytes, stream);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    try {
        hpz::Options options;
        options.chunk = 1u << 20;
        const size_t n = options.chunk + 37;
        std::vector<float> data(6 * n);
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = float(int(i % 101) - 50);
        data[n - 1] = 128;
        data.back() = -100;
        std::fill_n(data.data() + 4 * n, n, -0.0f);
        data[5 * n - 1] = 0.0f;
        input_begin = reinterpret_cast<uintptr_t>(data.data());
        input_end = input_begin + data.size() * sizeof(float);
        const float *p = data.data();
        const hpz::Fields fields{p, p + n, p + 2 * n, p + 3 * n, p + 4 * n, p + 5 * n, n};

        auto encode = [&](Memory mode) {
            memory = mode;
            fail_next = mode == Memory::FailAllocation;
            uploaded = copies = 0;
            const auto file = hpz::compress(fields, options);
            const size_t channels = options.positions_only ? 3 : 6;
            check(uploaded == n * channels * sizeof(float), "Expected one upload per field");
            check(!fail_next, "Allocation failure was not exercised");
            return file;
        };
        for (auto mode : {hpz::Mode::Fast, hpz::Mode::High}) {
            options.mode = mode;
            for (auto bound : {hpz::EbMode::Rel, hpz::EbMode::RelMin, hpz::EbMode::Abs}) {
                options.eb_mode = bound;
                options.eps_vel = bound == hpz::EbMode::Abs ? 0.25 : 1e-3;
                options.domain = {-128, 128, -128, 128, -128, 128};
                const auto file = encode(Memory::Available);
                check(copies == 6, "Expected a resident snapshot");
                check(file == encode(Memory::Limited), "Host range scan changed the output");
                check(copies == 12, "Expected two streamed chunks");
            }
        }
        const auto file = encode(Memory::Available);
        check(file == encode(Memory::FailAllocation), "Allocation fallback changed the output");
        options.positions_only = true;
        options.domain.reset();
        check(encode(Memory::Available) == encode(Memory::Limited), "XYZ range scans differ");

        options.positions_only = false;
        data.back() = std::numeric_limits<float>::infinity();
        try {
            encode(Memory::Limited);
            throw std::runtime_error("Host scan accepted nonfinite velocity");
        } catch (const std::invalid_argument &) {
            check(uploaded == 0, "Expected rejection before upload");
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
