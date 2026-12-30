#include "../src/codec_stream.cuh"
#include "../src/compression_pool.hpp"
#include "../src/golomb.cuh"
#include "../src/hilbert.cuh"
#include "../src/token_entropy.cuh"
#include "../src/velocity_quantization.cuh"
#include "hpz/hpz.hpp"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace hpz::detail;

static_assert(hpz::Options{}.mode == hpz::Mode::Fast);
static_assert(hpz::Options{}.entropy == hpz::Entropy::Token);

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
    DeviceBuffer<uint16_t> sizes(blocks);
    DeviceBuffer<uint64_t> offsets(blocks + 1);
    values.upload(input.data(), input.size());
    const ArraySource<T> source{values.get(), static_cast<uint32_t>(input.size())};
    plan_stream<T><<<blocks, superblock>>>(source, codes.get(), sizes.get());
    cuda_check(cudaGetLastError());

    std::vector<uint16_t> host_sizes(blocks);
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
    std::fill_n(input.data() + 6 * warp_size, warp_size, (T(1) << 27) - 1);
    std::fill_n(input.data() + 7 * warp_size, warp_size, T(1) << 27);
    for (size_t i = superblock; i < 2 * superblock; ++i)
        input[i] = max_value - static_cast<T>(i);
    input.back() = 13;
    coder_roundtrip(input);
    coder_roundtrip(std::vector<T>{0});
}

void token_code_roundtrip() {
    const uint32_t n = 5 * superblock + 11;
    const uint32_t blocks = superblocks(n);
    std::vector<uint64_t> values(n), decoded(n, UINT64_MAX);
    std::vector<uint8_t> contexts(n);
    std::vector<uint16_t> lengths(blocks, superblock);
    lengths[1] = 0;
    lengths.back() = n % superblock;
    for (uint32_t i = 0; i < n; ++i) {
        contexts[i] = i % gap_token_contexts;
        if (i % 19 == 0)
            values[i] = UINT64_MAX - i;
        else if (i % 7 == 0)
            values[i] = 1ull << (i % 64);
        else
            values[i] = i % 6;
    }

    DeviceBuffer<uint64_t> source(n), destination(n);
    DeviceBuffer<uint8_t> device_contexts(n);
    DeviceBuffer<uint16_t> slice_sizes(blocks);
    DeviceBuffer<uint32_t> error(1);
    source.upload(values.data(), n);
    destination.upload(decoded.data(), n);
    device_contexts.upload(contexts.data(), n);
    slice_sizes.upload(lengths.data(), blocks);
    cuda_zero(error.get(), sizeof(uint32_t));

    Stream stream;
    stream.word_count = size_t(n) * 2; // Raw control size for this coder test.
    const ArraySource<uint64_t> input{source.get(), n};
    try_token_stream<gap_token_contexts>(
        stream, TokenInput<ArraySource<uint64_t>>{input, n, slice_sizes.get(), device_contexts.get()});
    check(stream.token, "Token coder selected for the adversarial round trip");
    std::vector<uint8_t> file(stream.word_count * sizeof(uint32_t) + 1);
    stream.encoded->download(file.data() + 1, stream.word_count);
    stream.encoded.reset();
    stream.file_words = file.data() + 1;
    decode_token_stream(stream, n, gap_token_contexts, slice_sizes.get(), device_contexts.get(),
                        destination.get(), error.get());
    check_decode_error(error, "Token decoder rejected a valid stream");
    destination.download(decoded.data(), n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t expected = i % superblock < lengths[i / superblock] ? values[i] : UINT64_MAX;
        check(decoded[i] == expected, "Token round trip across sparse and full slices");
    }
    stream.codes[0] = token_code_bits + 1;
    rejects([&] {
        decode_token_stream(stream, n, gap_token_contexts, slice_sizes.get(), device_contexts.get(),
                            destination.get(), error.get());
    });
}

void token_preflight_matches_written_golomb() {
    constexpr uint32_t n = 4 * superblock + 37;
    for (const uint32_t value : {0u, 3u}) {
        std::vector<uint32_t> data(n, value);
        const DeviceBuffer<uint32_t> device(n);
        device.upload(data.data(), n);
        const ArraySource<uint32_t> source{device.get(), n};
        const TokenInput<ArraySource<uint32_t>> input{source, n, nullptr, nullptr};
        auto written = encode_stream<uint32_t>(source);
        const uint64_t golomb_bytes = written.codes.size() + written.word_count * sizeof(uint32_t);
        try_token_stream<1>(written, input);

        auto preflight = encode_stream<uint32_t>(source, [&](Stream &stream, uint64_t budget) {
            check(budget == golomb_bytes, "Token preflight must count the Golomb selectors");
            try_token_stream<1>(stream, input, budget);
        });
        check(written.token == (value == 3) && preflight.token == written.token,
              "Token preflight must retain the winning coder");
        check(preflight.codes == written.codes && preflight.sizes == written.sizes &&
              preflight.word_count == written.word_count, "Token preflight metadata differs");
        std::vector<uint32_t> a(written.word_count), b(preflight.word_count);
        written.encoded->download(a.data(), a.size());
        preflight.encoded->download(b.data(), b.size());
        check(a == b, "Token preflight payload differs");
    }
}

hpz::Options position_options() {
    hpz::Options options;
    options.mode = hpz::Mode::High;
    options.entropy = hpz::Entropy::Golomb;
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

void six_field_roundtrip(float scale, double position_bound, bool lorenzo, bool on_device = false,
                         uint32_t tile = 0) {
    constexpr uint32_t n = 2057;
    std::array<std::vector<float>, 6> data, result;
    float *out[6];
    for (int axis = 0; axis < 6; ++axis) {
        data[axis].resize(n);
        result[axis].resize(n);
        out[axis] = result[axis].data();
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t row = (i * 547) % n;
        const uint32_t cell = row < 1250 ? 0 : (row - 1250) / 100 + 1;
        for (int axis = 0; axis < 3; ++axis)
            data[axis][i] = (2.0f - 0.5f * axis) * cell;
        data[3][i] = (int(row % 13) - 6) * scale;
        data[4][i] = (int(row / 13 % 13) - 6) * scale;
        data[5][i] = (int(row / 169) - 6) * scale;
    }
    const hpz::Fields input{data[0].data(), data[1].data(), data[2].data(),
                            data[3].data(), data[4].data(), data[5].data(), n};
    hpz::Fields encoder_input = input;
    DeviceBuffer<float> device(on_device ? size_t(n) * 6 : 0);
    if (on_device) {
        float *fields[6];
        for (int axis = 0; axis < 6; ++axis) {
            fields[axis] = device.get() + size_t(axis) * n;
            cuda_check(cudaMemcpy(fields[axis], data[axis].data(), n * sizeof(float), cudaMemcpyHostToDevice));
        }
        encoder_input = {fields[0], fields[1], fields[2], fields[3], fields[4], fields[5], n, true};
    }
    hpz::Options options;
    options.mode = tile ? hpz::Mode::Fast : hpz::Mode::High;
    options.entropy = hpz::Entropy::Golomb;
    if (tile)
        options.tile = tile;
    options.eb_mode = hpz::EbMode::Abs;
    options.eps_pos = position_bound;
    options.eps_vel = 0.25;
    const auto file = hpz::compress(encoder_input, options);
    const auto info = hpz::inspect(file.data(), file.size());
    check(info.particles == n && !info.positions_only, "Six-field file flags");
    constexpr size_t scheme = 64 + 24 + 12;
    check(file[scheme] == (lorenzo ? 2 : 1), "Velocity scheme selection");
    check(hpz::decompress_chunk(file.data(), file.size(), 0, out) == n, "Six-field random access");
    if (on_device) {
        float *fields[6];
        for (int axis = 0; axis < 6; ++axis)
            fields[axis] = device.get() + size_t(axis) * n;
        hpz::decompress(file.data(), file.size(), fields, true);
        std::vector<float> axis_data(n);
        for (int axis = 0; axis < 6; ++axis) {
            cuda_check(cudaMemcpy(axis_data.data(), fields[axis], n * sizeof(float), cudaMemcpyDeviceToHost));
            check(axis_data == result[axis], "Device output matches host output");
        }
    }
    hpz::decompress_verified(file.data(), file.size(), input, out);

    std::vector<uint32_t> source_row(n);
    for (uint32_t i = 0; i < n; ++i)
        source_row[(i * 547) % n] = i;
    std::vector<bool> seen(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t row = 0;
        uint32_t place = 1;
        for (int axis = 3; axis < 6; ++axis) {
            const long digit = std::lround(result[axis][i] / scale) + 6;
            check(digit >= 0 && digit < 13, "Decoded velocity digit");
            const double diff = std::abs(double(result[axis][i]) - (digit - 6) * double(scale));
            check(diff <= options.eps_vel, "Strict velocity bound");
            row += digit * place;
            place *= 13;
        }
        check(row < n && !seen[row], "Six-field row bijection");
        seen[row] = true;
        if (tile)
            check(source_row[row] / tile == i / tile, "Velocity rows stay in their original tiles");

        const uint32_t cell = row < 1250 ? 0 : (row - 1250) / 100 + 1;
        for (int axis = 0; axis < 3; ++axis) {
            const double position = (2.0 - 0.5 * axis) * cell;
            check(std::abs(double(result[axis][i]) - position) <= position_bound, "Strict position bound");
        }
    }
    data[3][0] += 1000;
    rejects([&] { hpz::decompress_verified(file.data(), file.size(), input, out); });
}

void lossless_exceptions(hpz::Mode mode = hpz::Mode::High) {
    const float largest = std::numeric_limits<float>::max();
    const float tiny = std::numeric_limits<float>::denorm_min();
    constexpr uint32_t n = 4;
    float x[] = {0, tiny, largest, -largest};
    float y[] = {-0.0f, -0.0f, -0.0f, -0.0f};
    float z[] = {1, 1, 1, 1};
    float vx[] = {tiny, -1, largest, -tiny};
    float vy[] = {-largest, -largest, -largest, -largest};
    float vz[] = {0, 0, 0, 0};
    const hpz::Fields input{x, y, z, vx, vy, vz, n};

    hpz::Options options;
    options.mode = mode;
    options.entropy = hpz::Entropy::Golomb;
    options.eb_mode = hpz::EbMode::RelMin;
    auto file = hpz::compress(input, options);
    constexpr size_t exception_count = 64 + 24 + 120;
    check(file[exception_count] == 7, "Exception count");
    float output[6][n]{};
    float *out[] = {output[0], output[1], output[2], output[3], output[4], output[5]};
    const auto stats = hpz::decompress_with_stats(file.data(), file.size(), input, out, 1);
    check(stats.particles == n && stats.position_bytes + stats.velocity_bytes + stats.metadata_bytes == file.size(),
          "Verified field and file statistics");
    for (const auto &field : stats.fields)
        check(field.maximum_error == 0 && field.squared_error_sum == 0 && field.over_bound == 0,
              "Lossless field statistics");
    const float *expected[] = {x, y, z, vx, vy, vz};
    for (int axis = 0; axis < 6; ++axis)
        check(std::memcmp(output[axis], expected[axis], n * sizeof(float)) == 0, "Lossless exception data");

    options.positions_only = true;
    options.eb_mode = hpz::EbMode::Abs;
    options.eps_pos = 0;
    file = hpz::compress(input, options);
    check(file[exception_count] == 3, "Positions-only exceptions");
    hpz::decompress_verified(file.data(), file.size(), input, out);
    for (int axis = 0; axis < 3; ++axis)
        check(std::memcmp(output[axis], expected[axis], n * sizeof(float)) == 0, "Position exception data");
}

void legacy_multiset(const char *path) {
    std::ifstream fixture(path, std::ios::binary);
    const std::vector<uint8_t> file{std::istreambuf_iterator<char>(fixture), {}};
    check(!file.empty(), "Packed M2 fixture");
    const float x[] = {0, 1, 2, 0.1f}, y[] = {2, 3, 4, 2.1f}, z[] = {4, 5, 6, 4.1f};
    const float vx[] = {-1, 0, 2, 2}, vy[] = {2, 1, 5, 1}, vz[] = {3, 10, 6, 3};
    const hpz::Fields original{x, y, z, vx, vy, vz, 4};

    float decoded[6][4]{};
    float *out[6] = {decoded[0], decoded[1], decoded[2], decoded[3], decoded[4], decoded[5]};
    hpz::decompress_verified(file.data(), file.size(), original, out);
}

void sliced_chunks_and_empty_gaps() {
    const uint32_t n = min_chunk * 2 + 1;
    auto axis = std::vector<float>(n, 2);
    auto velocity = std::vector<float>(n, -1);
    const hpz::Fields data{axis.data(), axis.data(), axis.data(),
                           velocity.data(), velocity.data(), velocity.data(), n};
    hpz::Options options;
    options.mode = hpz::Mode::High;
    options.entropy = hpz::Entropy::Golomb;
    options.chunk = min_chunk;
    auto parallel = hpz::compress(data, options);
    options.streams = 1;
    const auto serial = hpz::compress(data, options);
    check(parallel == serial, "Stable output across CUDA stream counts");
    check(hpz::inspect(parallel.data(), parallel.size()).chunks == 3, "Multiple sliced chunks");

    std::vector<float> arrays[6];
    float *output[6];
    for (int field = 0; field < 6; ++field) {
        arrays[field].resize(n);
        output[field] = arrays[field].data();
    }
    // The final one-row slice has residual codes and no gap codes or words.
    check(hpz::decompress_chunk(parallel.data(), parallel.size(), 2, output) == 1, "Empty gap slice");
    hpz::decompress_verified(parallel.data(), parallel.size(), data, output, 3);
    for (int field = 0; field < 6; ++field)
        check(arrays[field] == (field < 3 ? axis : velocity), "Multi-stream decode output");
}

void reused_stream_payloads() {
    // Reuse a worker while the previous chunk is being assembled, with a
    // nonempty payload and a partial final chunk.
    std::vector<float> axis(2 * min_chunk + 137);
    for (size_t i = 0; i < axis.size(); ++i)
        axis[i] = float((i * 97) % 1021);
    const hpz::Fields fields{axis.data(), axis.data(), axis.data(), axis.data(), axis.data(), axis.data(),
                             axis.size()};
    hpz::Options options;
    options.chunk = min_chunk;
    options.entropy = hpz::Entropy::Token;
    std::vector<float> output(6 * axis.size());
    float *out[6];
    for (int i = 0; i < 6; ++i)
        out[i] = output.data() + i * axis.size();
    for (const auto mode : {hpz::Mode::High, hpz::Mode::Fast}) {
        options.mode = mode;
        options.streams = 2;
        const auto parallel = hpz::compress(fields, options);
        options.streams = 1;
        const auto serial = hpz::compress(fields, options);
        check(parallel == serial, "Stable payloads on reused CUDA streams");
        hpz::decompress_verified(serial.data(), serial.size(), fields, out, 2);
    }
    axis.back() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { hpz::compress(fields, options); });
}

void staged_host_input() {
    const size_t n = min_chunk + 137;
    std::vector<float> input[6];
    const DeviceBuffer<float> resident(n * 6);
    for (size_t axis = 0; axis < 6; ++axis) {
        auto &values = input[axis];
        values.resize(n);
        for (size_t i = 0; i < n; ++i)
            values[i] = (float((i * (97 + 2 * axis)) % 1021) - 512) / float(axis + 1);
        // Each field has its own extrema in the partial final chunk.
        values[n - 2] = -1024 - float(axis);
        values[n - 1] = 1024 + 2 * float(axis);
        cuda_transfer(resident.get() + axis * n, values.data(), n * sizeof(float),
                      cudaMemcpyHostToDevice);
    }
    const hpz::Fields host{input[0].data(), input[1].data(), input[2].data(),
                           input[3].data(), input[4].data(), input[5].data(), n};
    auto *data = resident.get();
    const hpz::Fields device{data, data + n, data + 2 * n,
                             data + 3 * n, data + 4 * n, data + 5 * n, n, true};
    hpz::Options options;
    options.chunk = min_chunk;
    options.streams = 2;
    for (const auto mode : {hpz::Mode::High, hpz::Mode::Fast}) {
        options.mode = mode;
        for (const auto entropy : {hpz::Entropy::Golomb, hpz::Entropy::Token}) {
            options.entropy = entropy;
            const auto file = hpz::compress(host, options);
            check(file == hpz::compress(device, options), "Six-field host and device archives differ");
        }
    }

    options.positions_only = true;
    options.streams = 1;
    options.eb_mode = hpz::EbMode::RelMin;
    check(hpz::compress(host, options) == hpz::compress(device, options),
          "Position-only host and device archives differ");
    options.eb_mode = hpz::EbMode::Abs;
    options.domain = std::array<double, 6>{-1030, 1030, -1030, 1030, -1030, 1030};
    check(hpz::compress(host, options) == hpz::compress(device, options),
          "Fixed-domain host and device archives differ");
}

void local_tile_offsets() {
    // A narrow translated tile, a wide tile, then a constant partial tile.
    constexpr uint32_t n = 2 * 4096 + 33;
    std::vector<float> x(n), y(n), z(n);
    for (uint32_t i = 0; i < n; ++i) {
        const float scale = i < 4096 ? 1 : i < 8192 ? 100 : 0;
        x[i] = 7000 + scale * (i % 59);
        y[i] = 500 + scale * (i % 61);
        z[i] = 1000 + scale * (i % 13);
    }
    hpz::Fields input{x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, n};
    auto options = position_options();
    options.mode = hpz::Mode::Fast;
    options.eb_mode = hpz::EbMode::Abs;
    options.eps_pos = 0.125;
    options.domain = std::array<double, 6>{0, 15000, 0, 15000, 0, 15000};
    auto decode = [&](const std::vector<uint8_t> &file) {
        std::vector<float> a(n), b(n), c(n);
        float *out[6]{a.data(), b.data(), c.data()};
        hpz::decompress_verified(file.data(), file.size(), input, out);
        std::vector<std::array<float, 3>> points(n);
        for (uint32_t i = 0; i < n; ++i)
            points[i] = {a[i], b[i], c[i]};
        std::sort(points.begin(), points.end());
        return points;
    };
    const auto reference = decode(hpz::compress(input, options));
    options.local_offsets = true;
    const auto file = hpz::compress(input, options);
    const auto dir = read_directory(file.data(), file.size());
    const auto chunk = read_chunk(file.data(), dir.chunks.front(), true);
    check(chunk.tile_bases.size() == 3 && chunk.tile_bases.back() != 0, "Missing local bases");
    check(decode(file) == reference, "Tile translation changed reconstructed positions");

    options.eps_pos = 0;
    const auto exact = hpz::compress(input, options);
    options.local_offsets = false;
    check(exact == hpz::compress(input, options), "Exception retry must restore global order");
    options.local_offsets = true;
    options.tile = 1024;
    rejects([&] { hpz::compress(input, options); });
}

void fast_positions() {
    constexpr uint32_t n = 8193;
    std::vector<float> x(n), y(n), z(n);
    std::vector<uint32_t> source_row(n);
    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t id = (row * 97) % n;
        source_row[id] = row;
        x[row] = id % 128;
        y[row] = id / 128;
        z[row] = 10 * (id % 33);
    }
    const hpz::Fields input{x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, n};
    auto options = position_options();
    options.mode = hpz::Mode::Fast;
    options.eb_mode = hpz::EbMode::Abs;

    std::vector<float> ox(n), oy(n), oz(n);
    float *out[6] = {ox.data(), oy.data(), oz.data()};
    struct TestCase {
        uint32_t tile;
        double bound;
    };
    constexpr TestCase cases[] = {{1024, 0.25}, {2048, 0.25}, {4096, 0.25}, {4096, 0.02}};
    for (const auto &[tile, bound] : cases) {
        options.tile = tile;
        options.eps_pos = bound;
        const auto encoded = hpz::compress(input, options);
        hpz::decompress_verified(encoded.data(), encoded.size(), input, out);
        std::vector<bool> seen(n);
        for (uint32_t row = 0; row < n; ++row) {
            const uint32_t id = std::lround(oy[row]) * 128 + std::lround(ox[row]);
            check(id < n && !seen[id], "FAST rows preserve the position bijection");
            seen[id] = true;
            const uint32_t from = source_row[id];
            check(row / tile == from / tile, "FAST position rows stay in their original tiles");
            check(std::abs(double(ox[row]) - x[from]) <= options.eps_pos &&
                  std::abs(double(oy[row]) - y[from]) <= options.eps_pos &&
                  std::abs(double(oz[row]) - z[from]) <= options.eps_pos, "FAST position bound");
        }
    }
    options.tile = 1536;
    rejects([&] { hpz::compress(input, options); });
}

constexpr uint64_t mib = 1ull << 20;
static_assert(recommended_pool_threshold(0, 32 * mib) == 0);
static_assert(recommended_pool_threshold(mib, 0) == 0);
static_assert(recommended_pool_threshold(mib, 32 * mib) == 32 * mib);
static_assert(recommended_pool_threshold(mib + 1, 32 * mib) == 64 * mib);
static_assert(recommended_pool_threshold(4 * mib, 32 * mib) == 128 * mib);
static_assert(recommended_pool_threshold(8 * mib, 32 * mib) == 128 * mib);
static_assert(recommended_pool_threshold(8 * mib + 1, 32 * mib) == 160 * mib);
static_assert(recommended_pool_threshold(16 * mib, 32 * mib) == 256 * mib);
static_assert(recommended_pool_threshold(1ull << 32, 32 * mib) == 512 * mib);

void compression_pool_scope() {
    cudaMemPool_t pool;
    cuda_check(cudaDeviceGetMemPool(&pool, 0));
    auto threshold = [&] {
        uint64_t value;
        cuda_check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &value));
        return value;
    };
    const uint64_t previous = threshold();
    const uint64_t raised = previous + 32 * mib;
    struct EarlyExit {};
    try {
        const CompressionPoolScope outer(0, raised);
        check(threshold() == raised, "Compression pool raises the threshold");
        {
            const CompressionPoolScope inner(0, 16 * mib);
            check(threshold() == raised, "Compression pool preserves a higher threshold");
        }
        throw EarlyExit{};
    } catch (const EarlyExit &) {
        check(threshold() == previous, "Compression pool restores the threshold on exception");
    }
}

void device_archives() {
    constexpr size_t n = 2 * min_chunk + 379;
    std::vector<float> x(n), y(n), z(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = float(i * 123457 % 112531) / 112531;
        y[i] = float(i * 397 % 8761) / 150;
        z[i] = float(i * 1151 % 113) - 40;
    }
    DeviceBuffer<float> dx(n), dy(n), dz(n);
    dx.upload(x.data(), n);
    dy.upload(y.data(), n);
    dz.upload(z.data(), n);
    hpz::Fields fields{dx.get(), dy.get(), dz.get(), nullptr, nullptr, nullptr, n, true};
    hpz::DeviceCompressor compressor;
    auto options = position_options();
    options.mode = hpz::Mode::Fast;
    options.chunk = min_chunk;
    auto compare = [&] {
        const auto expected = hpz::compress(fields, options);
        const auto archive = compressor.compress(fields, options);
        std::vector<uint8_t> bytes(archive.size);
        cuda_check(cudaMemcpy(bytes.data(), archive.data, bytes.size(), cudaMemcpyDeviceToHost));
        check(bytes == expected, "Device archive differs from original encoder");
    };
    for (uint32_t tile : {1024, 2048, 4096}) {
        options.tile = tile;
        for (double eps : {1e-2, 1e-5, 1e-3}) {
            options.eps_pos = eps;
            compare();
        }
    }
    options.local_offsets = true;
    compare();
    options.eps_pos = 1e-5;
    compare();
    options.local_offsets = false;
    compare();
    options.tile = 1024;
    for (size_t count : {0, 1, 31, 32, 1024, 1025, 8193}) {
        fields.n = count;
        compare();
    }
    options.eps_pos = 0;
    compare();
    fields.on_device = false;
    rejects([&] { compressor.compress(fields, options); });
}

void fast_xyz_ranges() {
    // Include identical tiles, varying digits separated by constant digits,
    // signed zeros and a tail. The extrema fall in different host partitions.
    constexpr size_t n = min_chunk + 37;
    std::vector<float> x(n), y(n), z(n, -0.0f);
    for (size_t i = superblock; i < n; ++i) {
        x[i] = static_cast<float>(int(i % 5) - 2);
        y[i] = static_cast<float>(i % 17);
    }
    x[superblock] = -128;
    x.back() = 128;
    z.back() = 0.0f;
    const hpz::Fields host{x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, n};
    DeviceBuffer<float> dx(n), dy(n), dz(n);
    dx.upload(x.data(), n);
    dy.upload(y.data(), n);
    dz.upload(z.data(), n);
    const hpz::Fields device{dx.get(), dy.get(), dz.get(), nullptr, nullptr, nullptr, n, true};
    auto options = position_options();
    options.mode = hpz::Mode::Fast;
    options.tile = superblock;
    std::vector<float> decoded(3 * n);
    float *out[6]{decoded.data(), decoded.data() + n, decoded.data() + 2 * n};
    for (double eps : {1e-2, 1e-3, 1e-4, 1e-5}) {
        options.eps_pos = eps;
        const auto file = hpz::compress(host, options);
        check(file == hpz::compress(device, options), "FAST XYZ host and device range equivalence");
        hpz::decompress_verified(file.data(), file.size(), host, out);
    }

    // A failed first candidate must trigger a full retry, including raw
    // patches, even if the other tiles were successfully encoded.
    options.eps_pos = 0;
    const hpz::Fields prefix{x.data(), y.data(), z.data(), nullptr, nullptr, nullptr, superblock + 1};
    const auto file = hpz::compress(prefix, options);
    hpz::decompress_verified(file.data(), file.size(), prefix, out);
    y.back() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { hpz::compress(host, options); });
    options.eb_mode = hpz::EbMode::Abs;
    options.eps_pos = 0.25;
    options.domain = {-128, 128, 0, 16, 0, 0};
    rejects([&] { hpz::compress(host, options); });
    y.back() = 17;
    rejects([&] { hpz::compress(host, options); });
}

void fast_joint_tiles() {
    // Include repeated keys, a complete tile and a partial final warp.
    constexpr size_t n = 4096 + 1031;
    std::vector<float> x(n), y(n), z(n), v(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t row = (i * 191) % 1531;
        x[i] = float(row % 41);
        y[i] = float(row % 19);
        z[i] = float(row % 11);
        v[i] = float(int(row % 461) - 230);
    }
    const hpz::Fields input{x.data(), y.data(), z.data(), v.data(), y.data(), x.data(), n};
    std::vector<float> decoded(6 * n);
    float *out[6];
    for (int axis = 0; axis < 6; ++axis)
        out[axis] = decoded.data() + axis * n;
    hpz::Options options;
    options.tile = 4096;
    // Exercise both Gap widths without switching to Lorenzo. Verification
    // independently sorts row IDs with the segmented radix sorter.
    for (double eps : {1e-3, 2e-4}) {
        options.eps_vel = eps;
        for (auto entropy : {hpz::Entropy::Token, hpz::Entropy::Golomb}) {
            options.entropy = entropy;
            const auto file = hpz::compress(input, options);
            hpz::decompress_verified(file.data(), file.size(), input, out, 1);
        }
    }
}

void edge_cases() {
    auto options = position_options();
    const auto empty = hpz::compress({}, options);
    check(hpz::inspect(empty.data(), empty.size()).particles == 0, "Empty HPZ file");
    hpz::decompress(empty.data(), empty.size(), nullptr, false);
    check(morton32(2047, 2047, 1023) == morton(2047, 2047, 1023), "32-bit Morton high bits");

    float x[2] = {0, std::nextafter(1.0f, 0.0f)};
    hpz::Fields fields{x, x, x, nullptr, nullptr, nullptr, 2};
    options.eb_mode = hpz::EbMode::Abs;
    options.eps_pos = 3 * 0x1p-23;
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
        const auto point = inverse_hilbert(hilbert({{a, b, c}}, bits), bits);
        check(point.axes[0] == a && point.axes[1] == b && point.axes[2] == c, "Hilbert round trip");
    }
}

} // namespace

int main(int argc, char **argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;

    try {
        test_coder<uint32_t>();
        test_coder<uint64_t>();
        token_code_roundtrip();
        token_preflight_matches_written_golomb();
        positions_roundtrip(hpz::EbMode::Abs, 0.25, false);
        positions_roundtrip(hpz::EbMode::Abs, 0.001, false);
        positions_roundtrip(hpz::EbMode::Rel, 0.0001, true);
        positions_roundtrip(hpz::EbMode::RelMin, 0.0001, false);
        multiple_chunks();
        six_field_roundtrip(1.0f, 0.25, false);
        six_field_roundtrip(256.0f, 0.25, false, true);
        six_field_roundtrip(256.0f, 0.001, true);
        lossless_exceptions();
        lossless_exceptions(hpz::Mode::Fast);
        fast_positions();
        local_tile_offsets();
        fast_xyz_ranges();
        device_archives();
        fast_joint_tiles();
        six_field_roundtrip(1.0f, 0.25, false, false, 1024);
        six_field_roundtrip(256.0f, 0.001, true, false, 1024);
        if (argc > 1)
            legacy_multiset(argv[1]);
        sliced_chunks_and_empty_gaps();
        reused_stream_payloads();
        staged_host_input();
        compression_pool_scope();
        edge_cases();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
