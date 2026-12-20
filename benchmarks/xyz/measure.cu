// Full HACC medium XYZ benchmark. Only the compression calls are timed.
#include "hpz/hpz.hpp"
#include "cudaWarpCompress.cuh"
#include "check.cuh"  // Generated from the upstream XnYGZip verifier by build.sh.

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
constexpr size_t n = 280953867;
constexpr size_t axis_bytes = n * sizeof(float);
constexpr int blocks = (n + 1023) / 1024;
using Columns = std::array<std::vector<float>, 3>;
using Triple = std::array<double, 3>;
struct Errors {
    Triple sse{}, maximum{};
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
double prepare(const Columns &input, Columns &scaled) {
    float lo = FLT_MAX, hi = -FLT_MAX;
#pragma omp parallel for reduction(min:lo) reduction(max:hi)
    for (size_t i = 0; i < n; ++i) {
        lo = std::min(lo, scaled[0][i]);
        hi = std::max(hi, scaled[0][i]);
        scaled[1][i] = input[1][i] * .25f;
        scaled[2][i] = input[2][i] * .25f;
    }
    return double(hi) - lo;
}

std::vector<uint8_t> gpz_encode(const Columns &p, float eps, int segment) {
    CudaWarpCompress encoder(CudaConfig(segment, false, 3, n, "abs", eps, eps, 32));
    float *data;
    unsigned char *scratch;
    XNYG_CHECK(cudaMalloc(&data, 3 * axis_bytes));
    XNYG_CHECK(cudaMalloc(&scratch, 4 * axis_bytes));
    for (int a = 0; a < 3; ++a)
        XNYG_CHECK(cudaMemcpy(data + a * n, p[a].data(), axis_bytes, cudaMemcpyHostToDevice));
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

Errors gpz_errors(const Columns &p, const std::vector<uint8_t> &file, float eps, int segment) {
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
            auto first = p[a].begin() + start;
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
            for (int a = 0; a < 3; ++a) {
                double error = double(p[a][source]) - decoded[a * n + start + i];
                partial[b].sse[a] += error * error;
                partial[b].maximum[a] = std::max(partial[b].maximum[a], std::abs(error));
            }
        }
    }
    Errors total;
    for (const auto &e : partial) total.merge(e);
    return total;
}

Errors xny_errors(const Columns &p, const xnyg::Compressed &c) {
    std::vector<float> out(3 * n);
    std::vector<uint8_t> kind(n);
    std::vector<int32_t> q(3 * n);
    xnyg::decompress(c, out.data(), out.data() + n, out.data() + 2*n, kind.data(), q.data(), blocks);
    std::vector<uint64_t> offset(blocks + 1);
    for (int b = 0; b < blocks; ++b) offset[b + 1] = offset[b] + c.sizes[b];
    if (offset.back() != c.payload.size()) throw std::runtime_error("Invalid XnYGZip sizes");
    std::vector<uint32_t> words((c.payload.size() + 3) / 4 + 4);
    std::memcpy(words.data(), c.payload.data(), c.payload.size());
    std::vector<ChunkResult> partial(blocks);
#pragma omp parallel for
    for (int b = 0; b < blocks; ++b) {
        const size_t start = b * xnyg::NB;
        partial[b] = check_chunk(p[0].data(), p[1].data(), p[2].data(), start,
                                 std::min<size_t>(xnyg::NB, n - start), out.data(), out.data() + n,
                                 out.data() + 2*n, kind.data(), q.data(), words.data(), offset[b] * 8,
                                 c.fh.qs, c.fh.ds, c.fh.eps);
    }
    Errors total;
    for (const auto &r : partial) {
        if (r.mismatches || r.violations) throw std::runtime_error("XnYGZip verification failed");
        for (int a = 0; a < 3; ++a) {
            total.sse[a] += r.axis_sse[a];
            total.maximum[a] = std::max(total.maximum[a], r.maximum[a]);
        }
    }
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
    if (fast) {
        options.mode = hpz::Mode::Fast;
        options.tile = 1024;
    } else {
        options.entropy = hpz::Entropy::Token;
    }
    options.eps_pos = target;
    const hpz::Fields fields{input[0].data(), input[1].data(), input[2].data(), nullptr, nullptr, nullptr, n};
    std::vector<double> wall;
    uint64_t bytes = 0;
    Errors errors;
    float eps = 0;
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
            const double requested = target * prepare(input, scaled);
            eps = float(requested);
            if (gp && eps > requested) eps = std::nextafter(eps, 0.f);
            manifest = "{\n  \"position\": \"" + codec + "\",\n  \"xyz_postscale\": [\n    1,\n    4,\n    4\n  ]\n}\n";
            if (gp) {
                file = gpz_encode(scaled, eps, segment);
            } else {
                compressed = xnyg::compress(scaled[0].data(), scaled[1].data(), scaled[2].data(),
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
            const auto stats = hpz::decompress_with_stats(file.data(), bytes, fields, out, options.streams);
            for (int a = 0; a < 3; ++a) {
                errors.sse[a] = stats.fields[a].squared_error_sum;
                errors.maximum[a] = stats.fields[a].maximum_error;
            }
        } else {
            if (!gp && !std::equal(sizes.begin(), sizes.end(), compressed.sizes.begin()))
                throw std::runtime_error("XnYGZip size table overflow");
            errors = gp ? gpz_errors(scaled, file, eps, segment) : xny_errors(scaled, compressed);
            for (int a : {1, 2}) {
                errors.sse[a] *= 16;
                errors.maximum[a] *= 4;
            }
        }
    }
    std::cout << std::setprecision(17) << "{\"codec\":\"" << codec << "\",\"target\":" << target
              << ",\"bytes\":" << bytes << ",\"points\":" << n;
    if (!hp) std::cout << ",\"epsilon\":" << eps;
    if (gp) std::cout << ",\"segment\":" << segment;
    if (!profile) {
        std::cout << ",\"wall_ms\":"; print_array(wall);
        std::cout << ",\"ranges\":"; print_array(ranges);
        std::cout << ",\"sse\":"; print_array(errors.sse);
        std::cout << ",\"max_error\":"; print_array(errors.maximum);
    }
    std::cout << "}" << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 3 && (argc != 4 || std::string(argv[3]) != "--profile"))
        throw std::runtime_error("Usage: measure DATASET XnYGZip|GPZ|HPZ|HPZ-FAST [--profile]");
    const std::string codec = argv[2];
    if (codec != "XnYGZip" && codec != "GPZ" && codec != "HPZ" && codec != "HPZ-FAST")
        throw std::runtime_error("Unknown codec");
    Columns input, scaled;
    Triple ranges;
    const char *files[]{"xx.f32", "yy.f32", "zz.f32"};
    for (int a = 0; a < 3; ++a) {
        const auto path = std::filesystem::path(argv[1]) / files[a];
        input[a].resize(n);
        if (std::filesystem::file_size(path) != axis_bytes ||
            !std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(input[a].data()), axis_bytes))
            throw std::runtime_error("Expected HACC medium XYZ");
        auto [lo, hi] = std::minmax_element(input[a].begin(), input[a].end());
        ranges[a] = double(*hi) - *lo;
    }
    if (ranges[1] != ranges[0] * 4 || ranges[2] != ranges[0] * 4)
        throw std::runtime_error("Unexpected HACC axis ranges");
    if (codec != "HPZ" && codec != "HPZ-FAST") {
        scaled[0] = std::move(input[0]);
        scaled[1].resize(n);
        scaled[2].resize(n);
    }
    const int segments[]{2, 2, 32, 64};
    const double targets[]{1e-2, 1e-3, 1e-4, 1e-5};
    for (int i = 0; i < 4; ++i)
        run(codec, input, scaled, ranges, targets[i], segments[i], argc == 4);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
