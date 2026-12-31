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

enum class Memory { Available, Limited, FailAllocation, Partial };
Memory memory;
size_t partial_bytes;
uintptr_t input_begin, input_end;
std::atomic<size_t> uploaded{}, copies{};
std::atomic<bool> fail_next{};
std::atomic<unsigned> range_reads{}, chunk_allocations{};
unsigned fail_chunk{};
uint8_t *archive_dst{};
size_t archive_download{};
constexpr uint32_t chunk = 1u << 20;

void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

} // namespace

extern "C" cudaError_t __real_cudaMemcpyAsync(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void *dst, const void *src, size_t bytes,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    if (kind == cudaMemcpyDeviceToHost && dst == archive_dst)
        archive_download = bytes;
    const auto address = reinterpret_cast<uintptr_t>(src);
    if (kind == cudaMemcpyHostToDevice && address >= input_begin && address < input_end) {
        uploaded += bytes;
        ++copies;
    }
    if (kind == cudaMemcpyDeviceToHost && bytes == 12 * sizeof(uint32_t) && (copies == 6 || copies == 3))
        ++range_reads;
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
    if (fail_next.exchange(false))
        return cudaErrorMemoryAllocation;
    if (bytes == 6 * sizeof(float) * chunk && ++chunk_allocations == fail_chunk)
        return cudaErrorMemoryAllocation;
    return __real_cudaMallocAsync(ptr, bytes, stream);
}

static void split_ranges() {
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
    auto encode = [&](Memory mode, unsigned fail = 0) {
        memory = mode;
        fail_chunk = fail;
        chunk_allocations = range_reads = 0;
        uploaded = copies = 0;
        return hpz::compress(fields, options);
    };
    const auto expected = encode(Memory::Available);
    check(copies == 6, "Expected complete staging");
    for (int workers : {1, 2, 3}) {
        options.streams = workers;
        const unsigned slots = std::max(workers, 2);
        partial_bytes = (96 * workers + 24 * slots) * size_t(chunk);
        check(encode(Memory::Partial) == expected, "Split extrema changed archive");
        check(range_reads == 1 && copies == 24 && uploaded == data.size() * sizeof(float),
              "Expected one GPU prefix reduction and a single upload per field and chunk");
        check(chunk_allocations == slots, "First upload must reuse a worker or prefetch slot");
        check(encode(Memory::Limited) == expected && !range_reads, "CPU fallback changed archive");
        if (workers == 1)
            check(chunk_allocations == 1, "Do not allocate a second slot on a tight memory budget");
    }
    options.streams = 1;
    partial_bytes = 144 * size_t(chunk);
    check(encode(Memory::Partial, 1) == expected && !range_reads && chunk_allocations >= 2,
          "Failed prefix allocation must fall back to CPU");
    check(encode(Memory::Partial, 2) == expected && range_reads == 1 && chunk_allocations >= 3,
          "Failed prefetch must discard stale input and reuse the merged extent");
    for (size_t i : {size_t(0), n - 1}) {
        const float saved = p[i];
        p[i] = std::numeric_limits<float>::quiet_NaN();
        try {
            encode(Memory::Partial);
            throw std::runtime_error("Split scan accepted a nonfinite value");
        } catch (const std::invalid_argument &) {
            check(copies == 6, "Invalid input should stop after the first chunk");
        }
        p[i] = saved;
    }
}

void split_xyz() {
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
        uploaded = copies = range_reads = 0;
        auto file = hpz::compress(fields, options);
        check(!fail_next && uploaded == data.size() * sizeof(float), "XYZ must upload every field once");
        return file;
    };
    options.streams = 1;
    const auto expected = encode(Memory::Available);
    check(copies == 3, "Expected resident XYZ for one stream");
    options.streams = 3;
    check(encode(Memory::Available) == expected && copies == 18 && range_reads == 1,
          "Multi-stream FAST XYZ must reuse the first upload with one global grid");
    check(encode(Memory::Limited) == expected && copies == 18 && !range_reads,
          "Partitioned XYZ scan changed the archive");
    check(encode(Memory::FailAllocation) == expected && copies == 18 && !range_reads,
          "Failed XYZ prefix allocation must fall back to host scanning");
}

void prepared_output() {
    memory = Memory::Available;
    input_begin = input_end = 0;
    const size_t n = 4 * size_t(chunk) + 37;
    std::vector<float> data(6 * n);
    uint32_t state = 12345;
    for (size_t a = 0; a < 6; ++a) {
        for (size_t i = 0; i < n; ++i) {
            state = state * 1664525u + 1013904223u;
            // The second chunk is more complex than the first, so preparing
            // output from the previous chunk's size must fall back safely.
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
        check(expected.size() > (16u << 20), "Expected output large enough for background preparation");
        options.streams = 3;
        check(hpz::compress(fields, options) == expected, "Parallel output preparation changed archive");
        if (mode == hpz::Mode::Fast) {
            memory = Memory::Limited;
            check(hpz::compress(fields, options) == expected, "Streamed output changed uneven chunks");
            memory = Memory::Available;
        }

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

static void caller_output() {
    // One long cell crosses three slice boundaries, followed by a short
    // final tile. Include nonzero gaps immediately after segment starts.
    constexpr size_t n = 4096 + 37;
    std::vector<float> x(n, 0.f), v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = float(int(i * 17 % 997) - 498);
    x.back() = 1.f;
    const hpz::Fields input{x.data(), x.data(), x.data(), v.data(), v.data(), v.data(), n};
    hpz::Options options;
    options.eps_vel = 6e-4; // 30-bit Hilbert key
    memory = Memory::Available;
    const auto expected = hpz::compress(input, options);
    std::vector<float> decoded(6 * n);
    float *out[6];
    for (unsigned axis = 0; axis < 6; ++axis)
        out[axis] = decoded.data() + axis * n;
    hpz::decompress_verified(expected.data(), expected.size(), input, out);
    std::vector<uint8_t> buf(expected.size() + 1, 0xa5);
    archive_dst = buf.data();
    try {
        hpz::compress_into(input, options, archive_dst, expected.size() - 1);
        throw std::runtime_error("Short archive buffer accepted");
    } catch (const std::length_error &) {
        check(std::all_of(buf.begin(), buf.end(), [](uint8_t b) { return b == 0xa5; }),
              "Short archive buffer modified");
    }
    for (auto mode : {Memory::Available, Memory::Limited}) {
        memory = mode;
        archive_download = 0;
        std::fill(buf.begin(), buf.end(), 0xa5);
        const auto bytes = hpz::compress_into(input, options, archive_dst, expected.size());
        check(bytes == expected.size() && std::equal(expected.begin(), expected.end(), buf.begin()) &&
              buf.back() == 0xa5, "Caller output differs from owned archive");
        if (mode == Memory::Available)
            check(archive_download == bytes, "Missing direct archive download");
    }
    archive_dst = nullptr;
    memory = Memory::Available;
    try {
        hpz::compress_into(input, options, nullptr, expected.size());
        throw std::runtime_error("Null archive buffer accepted");
    } catch (const std::invalid_argument &) {
    }
    // Exercise full and marked velocity keys across partial tiles and long
    // runs. The 30-bit key uses the marker, while a 33-bit key must stay wide.
    memory = Memory::Limited;
    for (auto entropy : {hpz::Entropy::Golomb, hpz::Entropy::Token}) {
        options.entropy = entropy;
        for (auto tile : {1024u, 2048u, 4096u}) {
            options.tile = tile;
            for (double eps : {6e-4, 3e-4}) {
                options.eps_vel = eps;
                const auto archive = hpz::compress(input, options);
                hpz::decompress_verified(archive.data(), archive.size(), input, out);
            }
        }
    }
    memory = Memory::Available;
    const auto empty = hpz::compress({}, options);
    check(hpz::compress_into({}, options, buf.data(), buf.size()) == empty.size() &&
          std::equal(empty.begin(), empty.end(), buf.begin()), "Empty archive output");
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    try {
        caller_output();
        split_ranges();
        split_xyz();
        prepared_output();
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
