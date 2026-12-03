#include "../src/cuda_util.cuh"
#include "../src/golomb.cuh"
#include "../src/morton.cuh"
#include "hpz/hpz.hpp"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace hpz::detail;

void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

template<class Operation>
void rejects(Operation run) {
    try {
        run();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("Expected rejection");
}

template<class T>
struct ArraySource {
    const T *values;
    uint32_t count;

    __device__ T operator()(uint32_t i) const { return values[i]; }
};

template<class T>
__global__ void decode_test_stream(StreamView stream, T *values) {
    __shared__ GolombShared shared;
    T value;
    if (decode_block(stream, shared, value))
        values[blockIdx.x * superblock + threadIdx.x] = value;
}

template<class T>
void coder_roundtrip(const std::vector<T> &input) {
    const uint32_t blocks = superblocks(input.size());
    DeviceBuffer<T> values(input.size()), decoded(size_t(blocks) * superblock);
    DeviceBuffer<uint8_t> codes(size_t(blocks) * codes_per_superblock);
    DeviceBuffer<uint32_t> sizes(blocks);
    DeviceBuffer<uint64_t> offsets(blocks + 1);
    values.upload(input.data(), input.size());
    const ArraySource<T> source{values.get(), static_cast<uint32_t>(input.size())};
    plan_stream<T><<<blocks, superblock>>>(source, codes.get(), sizes.get());
    cuda_check(cudaGetLastError());

    std::vector<uint32_t> host_sizes(blocks);
    sizes.download(host_sizes.data(), blocks);
    std::vector<uint64_t> host_offsets(blocks + 1);
    for (uint32_t i = 0; i < blocks; ++i)
        host_offsets[i + 1] = host_offsets[i] + host_sizes[i];
    offsets.upload(host_offsets.data(), host_offsets.size());
    DeviceBuffer<uint32_t> payload(host_offsets.back());
    write_stream<T><<<blocks, superblock>>>(source, codes.get(), offsets.get(), payload.get());
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemset(decoded.get(), 0xff, size_t(blocks) * superblock * sizeof(T)));
    decode_test_stream<<<blocks, superblock>>>(StreamView{codes.get(), offsets.get(), payload.get()},
                                               decoded.get());
    cuda_check(cudaGetLastError());
    std::vector<T> output(input.size());
    decoded.download(output.data(), output.size());
    check(output == input, "Golomb stream round trip");
}

template<class T>
void test_coder() {
    std::vector<T> input(2 * superblock + 3);
    const T max_value = std::numeric_limits<T>::max();
    std::fill_n(input.data() + warp_size, warp_size, max_value);
    input[2 * warp_size] = max_value;
    std::fill_n(input.data() + 3 * warp_size, warp_size, T(1) << (sizeof(T) * 8 - 1));
    std::fill_n(input.data() + 4 * warp_size, warp_size, T(15));
    input[6 * warp_size - 1] = 1 << 20;
    for (size_t i = superblock; i < 2 * superblock; ++i)
        input[i] = max_value - static_cast<T>(i);
    input.back() = 13;
    coder_roundtrip(input);
    coder_roundtrip(std::vector<T>{0});
}

hpz::Options position_options() {
    hpz::Options options;
    options.positions_only = true;
    return options;
}

void positions_roundtrip(hpz::EbMode mode, double eps, bool on_device) {
    constexpr unsigned n = 1103;
    std::vector<float> x(n), y(n), z(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned row = (i * 37) % n;
        x[i] = static_cast<float>(row) - 550.0f;
        y[i] = static_cast<float>((row * 51) % n) * 0.5f;
        z[i] = static_cast<float>((row * 71) % n) * 0.25f - 50.0f;
    }

    DeviceBuffer<float> dx(on_device ? n : 0), dy(on_device ? n : 0), dz(on_device ? n : 0);
    hpz::Fields fields{x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, n};
    if (on_device) {
        dx.upload(x.data(), n);
        dy.upload(y.data(), n);
        dz.upload(z.data(), n);
        fields = {dx.get(), dy.get(), dz.get(), nullptr, nullptr, nullptr, n, true};
    }
    auto options = position_options();
    options.eb_mode = mode;
    options.eps_pos = eps;
    const auto file = hpz::compress(fields, options);
    const auto info = hpz::inspect(file.data(), file.size());
    check(info.particles == n && info.chunks == 1, "File directory");

    std::vector<float> ox(n), oy(n), oz(n);
    float *out[6] = {ox.data(), oy.data(), oz.data()};
    if (on_device) {
        float *device_out[6] = {dx.get(), dy.get(), dz.get()};
        hpz::decompress(file.data(), file.size(), device_out, true);
        dx.download(ox.data(), n);
        dy.download(oy.data(), n);
        dz.download(oz.data(), n);
    } else {
        check(hpz::decompress_chunk(file.data(), file.size(), 0, out) == n, "Random-access chunk length");
    }

    std::vector<bool> seen(n);
    const double ranges[] = {n - 1.0, (n - 1) * 0.5, (n - 1) * 0.25};
    for (unsigned i = 0; i < n; ++i) {
        const unsigned row = std::lround(ox[i]) + 550;
        check(row < n && !seen[row], "Decoded positions must correspond to distinct original rows");
        seen[row] = true;
        const float original[] = {float(row) - 550.0f, float((row * 51) % n) * 0.5f,
                                  float((row * 71) % n) * 0.25f - 50.0f};
        const float reconstructed[] = {ox[i], oy[i], oz[i]};
        for (int axis = 0; axis < 3; ++axis) {
            const double bound = mode == hpz::EbMode::Abs ? eps :
                                 eps * ranges[mode == hpz::EbMode::RelMin ? 2 : axis];
            check(std::abs(double(original[axis]) - reconstructed[axis]) <= bound, "Strict position bound");
        }
    }

    rejects([&] { hpz::decompress_chunk(file.data(), file.size(), 1, out); });
    rejects([&] { hpz::inspect(file.data(), file.size() - 1); });
    auto damaged = file;
    damaged.back() ^= 1;
    rejects([&] { hpz::decompress(damaged.data(), damaged.size(), out, false); });

    // Change a code and recompute the CRC to exercise validation during GPU decode.
    constexpr size_t chunk_offset = 64 + 24;
    constexpr size_t first_code = chunk_offset + 128 + 2 * 22;
    damaged = file;
    damaged[first_code] = 255;
    const auto crc = crc32_z(0, damaged.data() + chunk_offset, damaged.size() - chunk_offset);
    for (int i = 0; i < 4; ++i)
        damaged[64 + 20 + i] = static_cast<uint8_t>(crc >> (i * 8));
    rejects([&] { hpz::decompress(damaged.data(), damaged.size(), out, false); });
}

void multiple_chunks() {
    const std::vector<float> x(min_chunk + 1, -0.0f);
    const std::vector<float> y(min_chunk + 1, std::numeric_limits<float>::max());
    const std::vector<float> z(min_chunk + 1, -std::numeric_limits<float>::denorm_min());
    auto options = position_options();
    options.chunk = min_chunk;
    const auto file = hpz::compress({x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, x.size()}, options);
    const auto info = hpz::inspect(file.data(), file.size());
    check(info.chunks == 2 && info.particles == x.size(), "Chunking");
    float a, b, c;
    float *out[6] = {&a, &b, &c};
    check(hpz::decompress_chunk(file.data(), file.size(), 1, out) == 1, "Partial final chunk");
    check(std::signbit(a) && b == y.back() && c == z.back(), "Exact constant axes");
}

void edge_cases() {
    auto options = position_options();
    const auto empty = hpz::compress({}, options);
    check(hpz::inspect(empty.data(), empty.size()).particles == 0, "Empty HPZ file");
    hpz::decompress(empty.data(), empty.size(), nullptr, false);

    float x[2] = {0, 1};
    hpz::Fields fields{x, x, x, nullptr, nullptr, nullptr, 2};
    options.eb_mode = hpz::EbMode::Abs;
    options.eps_pos = 0x1p-22;
    rejects([&] { hpz::compress(fields, options); });

    options.eps_pos = 0.25;
    options.domain = {0, 0.5, 0, 0.5, 0, 0.5};
    rejects([&] { hpz::compress(fields, options); });

    options.domain.reset();
    x[1] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { hpz::compress(fields, options); });

    for (int bits = 1; bits <= 21; ++bits) {
        const uint32_t a = (1u << bits) - 1;
        const uint32_t b = a ^ (a >> 1);
        const uint32_t c = a >> 1;
        const uint64_t key = morton(a, b, c);
        check(compact_bits(key) == a && compact_bits(key >> 1) == b && compact_bits(key >> 2) == c,
              "Morton round trip");
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;

    try {
        test_coder<uint32_t>();
        test_coder<uint64_t>();
        positions_roundtrip(hpz::EbMode::Abs, 0.25, false);
        positions_roundtrip(hpz::EbMode::Abs, 0.001, false);
        positions_roundtrip(hpz::EbMode::Rel, 0.0001, true);
        positions_roundtrip(hpz::EbMode::RelMin, 0.0001, false);
        multiple_chunks();
        edge_cases();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
