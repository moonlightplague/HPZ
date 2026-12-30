// Full-snapshot XYZ compression, including input preparation and host transfers.
#include "hpz/hpz.hpp"
#include "../../src/cuda_util.cuh"
#include "../../src/extent.hpp"
#include "cudaWarpCompress.cuh"
#include "check.cuh"  // Generated from the upstream XnYGZip verifier by build.sh.

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
// One complete snapshot per process.
size_t n, axis_bytes;
int blocks;
using View = std::array<const float *, 3>;
using Columns = std::array<std::vector<float>, 3>;
using Triple = std::array<double, 3>;
struct Errors {
    Triple sse{}, maximum{};
    void add(int axis, float original, float decoded, double postscale) {
        const double error = double(original) - float(double(decoded) * postscale);
        sse[axis] += error * error;
        maximum[axis] = std::max(maximum[axis], std::abs(error));
    }
    void merge(const Errors &other) {
        for (int a = 0; a < 3; ++a) {
            sse[a] += other.sse[a];
            maximum[a] = std::max(maximum[a], other.maximum[a]);
        }
    }
};

__global__ void xyz_begin() {}
__global__ void xyz_end() {}

// Both single-bound codecs use this adapter. Scaling by powers of two is
// exact on HACC. Include this pass in every wall-clock measurement.
double span(const std::vector<float> &values) {
    float lo = FLT_MAX, hi = -FLT_MAX;
#pragma omp parallel for reduction(min:lo) reduction(max:hi)
    for (size_t i = 0; i < n; ++i) {
        lo = std::min(lo, values[i]);
        hi = std::max(hi, values[i]);
    }
    return double(hi) - lo;
}

double prepare(const Columns &input, Columns &scaled, const Triple &ranges, Triple &post) {
    // HM1 spans agree to float precision. Use the tightest without rescaling.
    if (float(ranges[0]) == float(ranges[1]) && float(ranges[0]) == float(ranges[2]))
        return std::min({span(input[0]), span(input[1]), span(input[2])});

    if (ranges[1] != ranges[0] * 4 || ranges[2] != ranges[0] * 4) {
        // EXAALT has three different spans. Measure them on every call.
        const double x = span(input[0]);
        for (int a : {1, 2}) {
            post[a] = span(input[a]) / x;
#pragma omp parallel for
            for (size_t i = 0; i < n; ++i)
                scaled[a][i] = float(input[a][i] / post[a]);
        }
        return x;
    }
    // HACC has the exact ratio 1:4:4. Preserve the original fused pass.
    post = {1, 4, 4};
    float lo = FLT_MAX, hi = -FLT_MAX;
#pragma omp parallel for reduction(min:lo) reduction(max:hi)
    for (size_t i = 0; i < n; ++i) {
        lo = std::min(lo, input[0][i]);
        hi = std::max(hi, input[0][i]);
        scaled[1][i] = input[1][i] * .25f;
        scaled[2][i] = input[2][i] * .25f;
    }
    return double(hi) - lo;
}

std::vector<uint8_t> gpz_encode(const View &p, float eps, int segment) {
    CudaWarpCompress encoder(CudaConfig(segment, false, 3, n, "abs", eps, eps, 32));
    float *data;
    unsigned char *scratch;
    XNYG_CHECK(cudaMalloc(&data, 3 * axis_bytes));
    XNYG_CHECK(cudaMalloc(&scratch, 4 * axis_bytes));
    for (int a = 0; a < 3; ++a)
        XNYG_CHECK(cudaMemcpy(data + a * n, p[a], axis_bytes, cudaMemcpyHostToDevice));
    uint64_t size = 0;
    encoder.compress(data, scratch, &size, "none");
    if (encoder.getConfig().seg_size != segment || !size || size > 3 * axis_bytes)
        throw std::runtime_error("Unexpected GPZ segment or byte count");
    std::vector<uint8_t> file(size);
    XNYG_CHECK(cudaMemcpy(file.data(), data, size, cudaMemcpyDeviceToHost));
    XNYG_CHECK(cudaFree(scratch));
    XNYG_CHECK(cudaFree(data));
    return file;
}

Errors gpz_errors(const Columns &input, const Triple &post, const View &p,
                  const std::vector<uint8_t> &file, float eps, int segment) {
    unsigned char *encoded;
    float *output;
    XNYG_CHECK(cudaMalloc(&encoded, file.size()));
    XNYG_CHECK(cudaMalloc(&output, 3 * axis_bytes));
    XNYG_CHECK(cudaMemcpy(encoded, file.data(), file.size(), cudaMemcpyHostToDevice));
    CudaWarpCompress decoder;
    decoder.decompress(output, output + n, output + 2 * n, encoded, "none");
    std::vector<float> decoded(3 * n);
    XNYG_CHECK(cudaMemcpy(decoded.data(), output, 3 * axis_bytes, cudaMemcpyDeviceToHost));
    XNYG_CHECK(cudaFree(encoded));
    XNYG_CHECK(cudaFree(output));

    std::vector<Errors> partial(blocks);
    const float inv = 1.f / (2 * eps);
#pragma omp parallel for
    for (int b = 0; b < blocks; ++b) {
        const size_t start = b * 1024;
        const int count = std::min<size_t>(1024, n - start);
        float low[3];
        uint32_t span[3];
        for (int a = 0; a < 3; ++a) {
            auto first = p[a] + start;
            auto [lo, hi] = std::minmax_element(first, first + count);
            low[a] = *lo;
            span[a] = uint32_t(std::ceil((*hi - *lo) / (2 * segment * eps))) + 1;
        }
        // GPZ stably radix-sorts segment IDs in lane-major order.
        uint64_t keys[1024];
        for (int i = 0; i < count; ++i) {
            uint32_t id = 0;
            for (int a = 2; a >= 0; --a) {
                float q = std::fma(p[a][start + i], inv, -low[a] * inv);
                id = id * span[a] + uint32_t(q) / segment;
            }
            int lane_rank = (i % 32) * 32 + i / 32;
            keys[i] = (uint64_t(id & 0x7fffffff) << 10) | lane_rank;
        }
        std::sort(keys, keys + count);
        for (int i = 0; i < count; ++i) {
            int rank = keys[i] & 1023;
            size_t source = start + (rank % 32) * 32 + rank / 32;
            for (int a = 0; a < 3; ++a)
                partial[b].add(a, input[a][source], decoded[a * n + start + i], post[a]);
        }
    }
    Errors total;
    for (const auto &e : partial) total.merge(e);
    return total;
}

Errors xny_errors(const Columns &input, const Triple &post, const View &p, const xnyg::Compressed &c) {
    std::vector<float> out(3 * n);
    std::vector<uint8_t> kind(n);
    std::vector<int32_t> q(3 * n);
    xnyg::decompress(c, out.data(), out.data() + n, out.data() + 2*n, kind.data(), q.data(), blocks);
    std::vector<uint64_t> offset(blocks + 1);
    for (int b = 0; b < blocks; ++b) offset[b + 1] = offset[b] + c.sizes[b];
    if (offset.back() != c.payload.size()) throw std::runtime_error("Invalid XnYGZip sizes");
    std::vector<uint32_t> words((c.payload.size() + 3) / 4 + 4);
    std::memcpy(words.data(), c.payload.data(), c.payload.size());
    std::vector<Errors> partial(blocks);
    int invalid = 0;
#pragma omp parallel for reduction(+:invalid)
    for (int b = 0; b < blocks; ++b) {
        const size_t start = b * xnyg::NB;
        float matched[xnyg::NB][3];
        const auto r = check_chunk(p[0], p[1], p[2], start,
                                   std::min<size_t>(xnyg::NB, n - start), out.data(), out.data() + n,
                                   out.data() + 2*n, kind.data(), q.data(), words.data(), offset[b] * 8,
                                   c.fh.qs, c.fh.ds, c.fh.eps, matched);
        invalid += (r.mismatches || r.violations);
        for (size_t i = 0; i < std::min<size_t>(xnyg::NB, n - start); ++i)
            for (int a = 0; a < 3; ++a)
                partial[b].add(a, input[a][start + i], matched[i][a], post[a]);
    }
    if (invalid) throw std::runtime_error("XnYGZip verification failed");
    Errors total;
    for (const auto &e : partial) total.merge(e);
    return total;
}

template<class Values>
void print_array(const Values &values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i)
        std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}

void run(const std::string &codec, const Columns &input, Columns &scaled, const Triple &ranges,
         double target, int segment, bool profile) {
    const bool fast = codec == "HPZ-FAST", hp = codec == "HPZ" || fast, gp = codec == "GPZ";
    hpz::Options options;
    options.positions_only = true;
    options.mode = fast ? hpz::Mode::Fast : hpz::Mode::High;
    options.entropy = fast ? hpz::Entropy::Golomb : hpz::Entropy::Token;
    if (fast) {
        options.local_offsets = std::getenv("XYZ_LOCAL_OFFSETS") != nullptr;
        options.tile = options.local_offsets || std::getenv("XYZ_TILE_4096") ? 4096 : 1024;
    }
    options.eps_pos = target;
    const hpz::Fields fields{input[0].data(), input[1].data(), input[2].data(), nullptr, nullptr, nullptr, n};
    std::vector<double> wall, decode;
    uint64_t bytes = 0;
    Errors errors;
    float eps = 0;
    Triple post{1, 1, 1};
    View p{input[0].data(), input[1].data(), input[2].data()};
    for (int rep = -1; rep < 5; ++rep) {
        std::vector<uint8_t> file;
        xnyg::Compressed compressed;
        std::vector<uint16_t> sizes;
        std::string manifest;
        if (profile && rep >= 0) {
            xyz_begin<<<1,1>>>();
            XNYG_CHECK(cudaDeviceSynchronize());
        }
        const auto start = std::chrono::steady_clock::now();
        if (hp) {
            file = hpz::compress(fields, options);
        } else {
            const double requested = target * prepare(input, scaled, ranges, post);
            eps = float(requested);
            if (gp && eps > requested) eps = std::nextafter(eps, 0.f);
            if (post[1] != 1 || post[2] != 1) {
                p[1] = scaled[1].data();
                p[2] = scaled[2].data();
                std::ostringstream meta;
                meta << std::setprecision(17) << "{\n  \"position\": \"" << codec
                     << "\",\n  \"xyz_postscale\": [\n    1,\n    " << post[1]
                     << ",\n    " << post[2] << "\n  ]\n}\n";
                manifest = meta.str();
            }
            if (gp) {
                file = gpz_encode(p, eps, segment);
            } else {
                compressed = xnyg::compress(p[0], p[1], p[2],
                                             n, eps, xnyg::Config{}, false, blocks);
                sizes.assign(compressed.sizes.begin(), compressed.sizes.end());
            }
        }
        XNYG_CHECK(cudaDeviceSynchronize());
        const auto stop = std::chrono::steady_clock::now();
        if (profile && rep >= 0) {
            xyz_end<<<1,1>>>();
            XNYG_CHECK(cudaDeviceSynchronize());
        }
        const uint64_t current = manifest.size() + (hp || gp ? file.size() : compressed.file_bytes());
        if (rep >= 0) {
            if (current != bytes) throw std::runtime_error("Inconsistent compressed size");
            wall.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        }
        bytes = current;
        if (rep != 4 || profile) continue;
        if (hp) {
            std::vector<float> output(3 * n);
            float *out[6]{output.data(), output.data() + n, output.data() + 2*n};
            if (fast && options.tile == 4096) {
                for (int k = -1; k < 5; ++k) {
                    const auto t = std::chrono::steady_clock::now();
                    hpz::decompress(file.data(), bytes, out, false, options.streams);
                    if (k >= 0)
                        decode.push_back(std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t).count());
                }
            }
            const auto stats = hpz::decompress_with_stats(file.data(), bytes, fields, out, options.streams);
            for (int a = 0; a < 3; ++a) {
                errors.sse[a] = stats.fields[a].squared_error_sum;
                errors.maximum[a] = stats.fields[a].maximum_error;
            }
        } else {
            if (!gp && !std::equal(sizes.begin(), sizes.end(), compressed.sizes.begin()))
                throw std::runtime_error("XnYGZip size table overflow");
            errors = gp ? gpz_errors(input, post, p, file, eps, segment)
                        : xny_errors(input, post, p, compressed);
        }
    }
    std::cout << std::setprecision(17) << "{\"codec\":\"" << codec << "\",\"target\":" << target
              << ",\"bytes\":" << bytes << ",\"points\":" << n;
    if (!hp) {
        std::cout << ",\"epsilon\":" << eps << ",\"postscale\":";
        print_array(post);
    }
    if (gp) std::cout << ",\"segment\":" << segment;
    if (!profile) {
        std::cout << ",\"wall_ms\":"; print_array(wall);
        if (!decode.empty()) {
            std::cout << ",\"decode_ms\":"; print_array(decode);
        }
        std::cout << ",\"ranges\":"; print_array(ranges);
        std::cout << ",\"sse\":"; print_array(errors.sse);
        std::cout << ",\"max_error\":"; print_array(errors.maximum);
    }
    std::cout << "}" << std::endl;
}
#include "device_measure.cuh"
} // namespace

int main(int argc, char **argv) try {
    const bool device = argc == 4 && std::string(argv[3]) == "--device";
    if (!device && argc != 3 && (argc != 4 || std::string(argv[3]) != "--profile"))
        throw std::runtime_error("Usage: measure DATASET XnYGZip|GPZ|HPZ|HPZ-FAST [--profile|--device]");
    const std::string codec = argv[2];
    if (codec != "XnYGZip" && codec != "GPZ" && codec != "HPZ" && codec != "HPZ-FAST")
        throw std::runtime_error("Unknown codec");
    axis_bytes = std::filesystem::file_size(std::filesystem::path(argv[1]) / "xx.f32");
    n = axis_bytes / sizeof(float);
    if (!n || axis_bytes % sizeof(float) || n > INT_MAX)
        throw std::runtime_error("Invalid float32 column length");
    blocks = (n + 1023) / 1024;
    Columns input, scaled;
    Triple ranges;
    const char *files[]{"xx.f32", "yy.f32", "zz.f32"};
    for (int a = 0; a < 3; ++a) {
        const auto path = std::filesystem::path(argv[1]) / files[a];
        input[a].resize(n);
        if (std::filesystem::file_size(path) != axis_bytes ||
            !std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(input[a].data()), axis_bytes))
            throw std::runtime_error("Expected equally sized float32 XYZ columns");
        ranges[a] = span(input[a]);
        if (!std::isfinite(ranges[a]) || ranges[a] <= 0)
            throw std::runtime_error("Expected finite positive coordinate spans");
    }
    if (codec == "XnYGZip" || codec == "GPZ") {
        if (float(ranges[0]) != float(ranges[1]) || float(ranges[0]) != float(ranges[2])) {
            scaled[1].resize(n);
            scaled[2].resize(n);
        }
    }
    const int segments[]{2, 2, 32, 64};
    const double targets[]{1e-2, 1e-3, 1e-4, 1e-5};
    if (device && codec == "HPZ") throw std::runtime_error("Device suite requires HPZ-FAST");
    for (int i = 0; i < 4; ++i) {
        if (device)
            run_device(codec, input, scaled, ranges, targets[i], segments[i]);
        else
            run(codec, input, scaled, ranges, targets[i], segments[i], argc == 4);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
