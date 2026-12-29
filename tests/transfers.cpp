#include "hpz/hpz.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

enum class Memory { Available, Limited, FailAllocation, Partial };
Memory memory;
size_t partial_bytes;
uintptr_t input_begin, input_end;
size_t uploaded{}, copies{};
bool fail_next{};
unsigned range_allocations{}, chunk_allocations{};
constexpr uint32_t chunk = 1u << 20;

void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

} // namespace

extern "C" cudaError_t __real_cudaMemcpyAsync(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void *dst, const void *src, size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    check(!((kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToHost) &&
            (bytes == 252 * 4 || bytes == 9 * 252 * 4)), "Unexpected histogram or codebook transfer");
    const auto address = reinterpret_cast<uintptr_t>(src);
    if (kind == cudaMemcpyHostToDevice && address >= input_begin && address < input_end) {
        uploaded += bytes;
        ++copies;
    }
    check(!(kind == cudaMemcpyDeviceToHost && bytes == 12 * sizeof(uint32_t)),
          "Raw extrema must stay on device");
    return __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
}

extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t *available, size_t *total) {
    *total = size_t(1) << 30;
    *available = memory == Memory::Limited ? 0 : *total;
    if (memory == Memory::Partial)
        *available = partial_bytes;
    return cudaSuccess;
}

extern "C" cudaError_t __real_cudaMallocAsync(void **, size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMallocAsync(void **ptr, size_t bytes, cudaStream_t stream) {
    // Only the first allocation after staging all columns can be the range
    // buffer. A partial final tile may also allocate 48 bytes much later.
    if (bytes == 12 * sizeof(uint32_t) && (copies == 3 || copies == 6) &&
        uploaded == input_end - input_begin && !range_allocations)
        ++range_allocations;
    if (fail_next) {
        fail_next = false;
        return cudaErrorMemoryAllocation;
    }
    if (bytes == 6 * sizeof(float) * chunk)
        ++chunk_allocations;
    return __real_cudaMallocAsync(ptr, bytes, stream);
}

static void joint_ranges() {
    const size_t n = 3 * chunk + 37;
    std::vector<float> data(6 * n);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = float(int(i % 101) - 50);
    float *p = data.data();
    input_begin = reinterpret_cast<uintptr_t>(p);
    input_end = input_begin + data.size() * sizeof(float);
    // Test both signed-zero tie directions and extrema unique to each part.
    std::fill_n(p, chunk, -0.0f);
    std::fill(p + chunk, p + n, 0.0f);
    std::fill_n(p + n, chunk, 0.0f);
    std::fill(p + n + chunk, p + 2 * n, -0.0f);
    p[2 * n] = -128;
    p[3 * n - 1] = 128;
    p[3 * n] = 512;
    data.back() = -512;
    const hpz::Fields fields{p, p + n, p + 2 * n, p + 3 * n, p + 4 * n, p + 5 * n, n};
    hpz::Options options;
    options.chunk = chunk;
    auto encode = [&](Memory mode) {
        memory = mode;
        chunk_allocations = range_allocations = 0;
        uploaded = copies = 0;
        return hpz::compress(fields, options);
    };
    const auto expected = encode(Memory::Available);
    check(copies == 6, "Expected complete staging");
    check(range_allocations == 1, "Default scan must run on GPU");
    for (int workers : {1, 2, 3}) {
        options.streams = workers;
        partial_bytes = 144 * size_t(chunk);
        check(encode(Memory::Partial) == expected, "Serial scan changed archive");
        check(!range_allocations && copies == 24 && uploaded == data.size() * sizeof(float),
              "Expected CPU fallback with one upload per field and chunk");
        check(chunk_allocations == 1, "Only one input slot should be used");
        check(encode(Memory::Limited) == expected && !range_allocations, "CPU fallback changed archive");
    }
    for (size_t i : {size_t(0), n - 1}) {
        const float saved = p[i];
        p[i] = std::numeric_limits<float>::quiet_NaN();
        try {
            encode(Memory::Partial);
            throw std::runtime_error("Fallback scan accepted a nonfinite value");
        } catch (const std::invalid_argument &) {
            check(!copies, "Invalid host fallback must fail before upload");
        }
        p[i] = saved;
    }
}

void xyz_ranges() {
    constexpr size_t n = 5 * chunk + 37;
    std::vector<float> data(3 * n);
    float *p = data.data();
    input_begin = reinterpret_cast<uintptr_t>(p);
    input_end = input_begin + data.size() * sizeof(float);
    std::fill_n(p, chunk, -0.0f);
    p[n] = -64;
    p[2 * n - 1] = 128;
    for (size_t i = 0; i < n; ++i)
        p[2 * n + i] = float(i % 113);
    const hpz::Fields fields{p, p + n, p + 2 * n, nullptr, nullptr, nullptr, n};
    hpz::Options options;
    options.positions_only = true;
    options.chunk = chunk;
    auto encode = [&](Memory mode) {
        memory = mode;
        fail_next = mode == Memory::FailAllocation;
        uploaded = copies = range_allocations = 0;
        auto file = hpz::compress(fields, options);
        check(!fail_next && uploaded == data.size() * sizeof(float), "XYZ must upload every field once");
        return file;
    };
    options.streams = 1;
    const auto expected = encode(Memory::Available);
    check(copies == 3, "Expected resident XYZ for one stream");
    options.streams = 3;
    check(encode(Memory::Available) == expected && copies == 3 && range_allocations == 1,
          "Compatibility option must preserve GPU scan");
    check(encode(Memory::Limited) == expected && copies == 18 && !range_allocations,
          "Serial XYZ scan changed the archive");
    check(encode(Memory::FailAllocation) == expected && copies == 18 && !range_allocations,
          "Failed XYZ prefix allocation must fall back to host scanning");
}

void uneven_output() {
    memory = Memory::Available;
    input_begin = input_end = 0;
    const size_t n = 4 * size_t(chunk) + 37;
    std::vector<float> data(6 * n);
    uint32_t state = 12345;
    for (size_t a = 0; a < 6; ++a) {
        for (size_t i = 0; i < n; ++i) {
            state = state * 1664525u + 1013904223u;
            // Exercise output growth after a small first chunk.
            const uint32_t levels = i >= chunk && i < 2 * size_t(chunk) ? 1000000u : 2000u;
            data[a * n + i] = float(state % levels) / float(levels);
        }
    }
    float *p = data.data();
    const hpz::Fields fields{p, p + n, p + 2 * n, p + 3 * n, p + 4 * n, p + 5 * n, n};
    hpz::Options options;
    options.chunk = chunk;
    options.eps_pos = options.eps_vel = 1e-3;

    for (auto mode : {hpz::Mode::Fast, hpz::Mode::High}) {
        options.mode = mode;
        options.streams = 1;
        const auto expected = hpz::compress(fields, options);
        check(expected.size() > (16u << 20), "Expected output large enough for large archive coverage");
        options.streams = 3;
        check(hpz::compress(fields, options) == expected, "Stream hint changed archive");

        std::vector<float> decoded(6 * n);
        float *out[6];
        for (int a = 0; a < 6; ++a)
            out[a] = decoded.data() + a * n;
        hpz::decompress_verified(expected.data(), expected.size(), fields, out, options.streams);
    }

    // A position outside the requested domain fails during encoding.
    options.mode = hpz::Mode::Fast;
    options.streams = 1;
    options.domain = std::array<double, 6>{0, 0.5, 0, 1, 0, 1};
    bool rejected = false;
    try {
        hpz::compress(fields, options);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "Expected out-of-domain input to fail");
    options.domain.reset();
    check(!hpz::compress(fields, options).empty(), "Compression failed after rejected input");
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    try {
        joint_ranges();
        xyz_ranges();
        uneven_output();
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
