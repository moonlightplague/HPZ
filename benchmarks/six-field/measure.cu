#include "../../src/quantization.cuh"
#include "cudaWarpCompress.cuh"
#define XNYGZIP_NO_MAIN
#include "xnygzip.cu"
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>

cudaError_t set_gpz_order(uint16_t *);

namespace {
using hpz::detail::DeviceBuffer;
using Bytes = std::vector<uint8_t>;
using Values = std::array<double, 6>;
using Clock = std::chrono::steady_clock;
void check(cudaError_t result) { hpz::detail::cuda_check(result); }
hpz::Fields fields(const float *p, size_t n, bool device) {
    return {p, p+n, p+2*n, p+3*n, p+4*n, p+5*n, n, device};
}
#include "../common/device_timer.cuh"
#include "adapter.cuh"

__global__ void xyz_begin() {}
__global__ void xyz_decode() {}
__global__ void xyz_end() {}

struct Errors {
    Values maximum{}, sse{};
};

Errors verify(Adapter &adapter, const float *input, const float *output) {
    const size_t n = adapter.n;
    std::vector<uint16_t> order(n);
    adapter.order.download(order.data(), n);
    std::vector<Errors> partial(adapter.blocks);
    int invalid = 0;
#pragma omp parallel for reduction(+:invalid)
    for (int b = 0; b < adapter.blocks; ++b) {
        const size_t start = size_t(b)*1024, count = std::min<size_t>(1024, n-start);
        bool seen[1024]{};
        auto &e = partial[b];
        for (size_t i = 0; i < count; ++i) {
            const auto source = order[start+i];
            if (source >= count || seen[source]) {
                ++invalid;
                continue;
            }
            seen[source] = true;
            for (int a = 0; a < 6; ++a) {
                double d = double(input[a*n+start+source]) - output[a*n+start+i];
                if (!std::isfinite(d)) ++invalid;
                e.maximum[a] = std::max(e.maximum[a], std::abs(d));
                e.sse[a] += d*d;
            }
        }
    }
    if (invalid) throw std::runtime_error("Non-bijective row map or nonfinite reconstruction");
    Errors total;
    for (const auto &e : partial)
        for (int a = 0; a < 6; ++a) {
            total.maximum[a] = std::max(total.maximum[a], e.maximum[a]);
            total.sse[a] += e.sse[a];
        }
    return total;
}

template<class T>
void print_array(const char *name, const T &values) {
    std::cout << ",\"" << name << "\":[";
    for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}

void measure(const std::string &codec, const float *input, size_t n, Values ranges,
             double target, int segment, bool device, bool profile) {
    const bool hp = codec == "HPZ-FAST";
    hpz::Options options;
    options.eps_pos = options.eps_vel = target;
    auto original = fields(input, n, false);
    std::vector<float> output(6*n);
    float *out[6];
    for (int a = 0; a < 6; ++a) out[a] = output.data()+a*n;
    DeviceBuffer<float> data(device || !hp ? 6*n : 0);
    hpz::DeviceCompressor encoder;
    DeviceTimer timer;
    std::unique_ptr<Adapter> adapter;
    if (!hp) adapter = std::make_unique<Adapter>(n, codec == "GPZ");
    std::vector<double> wall, events, encode, decode;
    double first_ms = 0;
    size_t bytes = 0;
    Errors errors;
    for (int rep = -1; rep < 5; ++rep) {
        Bytes file;
        Package package;
        const bool trace = profile && rep >= 0;
        if (trace) {
            xyz_begin<<<1,1>>>();
            check(cudaDeviceSynchronize());
        }
        if (device) {
            data.upload(input, 6*n);
            timer.arm();
        }
        const auto start = Clock::now();
        if (hp) {
            if (device)
                package.first = encoder.compress(fields(data.get(), n, true), options);
            else
                file = hpz::compress(original, options);
        } else {
            if (!device) data.upload(input, 6*n);
            package = adapter->encode(data.get(), target, segment);
            if (!device) file = package.download();
        }
        check(cudaDeviceSynchronize());
        const auto encoded = Clock::now();
        if (device) {
            double ms;
            double elapsed = timer.finish(ms);
            if (rep < 0) first_ms = elapsed;
            else {
                events.push_back(elapsed);
                wall.push_back(ms);
            }
            if (rep == 4) file = package.download();
        }
        const size_t size = device ? package.size() : file.size();
        if (!size || (rep >= 0 && size != bytes)) throw std::runtime_error("Inconsistent archive size");
        bytes = size;
        if (device && rep != 4) continue;
        if (trace) {
            xyz_decode<<<1,1>>>();
            check(cudaDeviceSynchronize());
        }
        const auto decoding = Clock::now();
        if (hp)
            hpz::decompress(file.data(), bytes, out, false, options.streams);
        else {
            adapter->decode(file, data.get());
            data.download(output.data(), 6*n);
        }
        check(cudaDeviceSynchronize());
        const auto stop = Clock::now();
        if (trace) {
            xyz_end<<<1,1>>>();
            check(cudaDeviceSynchronize());
        }
        if (!device && rep >= 0) {
            encode.push_back(std::chrono::duration<double,std::milli>(encoded-start).count());
            decode.push_back(std::chrono::duration<double,std::milli>(stop-decoding).count());
        }
        if (rep != 4 || profile) continue;
        if (hp) {
            const auto stats = hpz::decompress_with_stats(file.data(), bytes, original, out, options.streams);
            if (stats.particles != n) throw std::runtime_error("Particle count mismatch");
            for (int a = 0; a < 6; ++a) {
                errors.maximum[a] = stats.fields[a].maximum_error;
                errors.sse[a] = stats.fields[a].squared_error_sum;
            }
        } else errors = verify(*adapter, input, output.data());
    }
    std::cout << std::setprecision(17) << "{\"codec\":\"" << codec << "\",\"target\":" << target
              << ",\"bytes\":" << bytes << ",\"points\":" << n;
    if (!profile) {
        print_array("ranges", ranges);
        print_array("sse", errors.sse);
        print_array("max_error", errors.maximum);
        if (device) {
            std::cout << ",\"range_scan_timed\":false,\"first_ms\":" << first_ms;
            print_array("event_ms", events);
            print_array("wall_ms", wall);
        } else {
            print_array("encode_ms", encode);
            print_array("decode_ms", decode);
        }
    }
    std::cout << "}" << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
    const bool device = argc == 4 && std::string(argv[3]) == "--device";
    const bool profile = argc == 4 && std::string(argv[3]) == "--profile";
    if (!device && !profile && argc != 3)
        throw std::runtime_error("Usage: measure DIR HPZ-FAST|GPZ|XnYGZip [--device|--profile]");
    const std::string codec = argv[2];
    if (codec != "HPZ-FAST" && codec != "GPZ" && codec != "XnYGZip")
        throw std::runtime_error("Unknown codec");
    const auto dir = std::filesystem::path(argv[1]);
    const size_t n = std::filesystem::file_size(dir/"xx.f32")/4;
    if (!n || n > INT_MAX) throw std::runtime_error("Unexpected size");
    std::vector<float> input(6*n);
    const char *files[]{"xx.f32","yy.f32","zz.f32","vx.f32","vy.f32","vz.f32"};
    for (int a = 0; a < 6; ++a) {
        auto path = dir/files[a];
        if (std::filesystem::file_size(path) != 4*n ||
            !std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(input.data()+a*n), 4*n))
            throw std::runtime_error("Invalid column " + path.string());
    }
    const auto extent = hpz::detail::measure_host_extent(fields(input.data(), n, false), 0, 6);
    Values ranges;
    for (int a = 0; a < 6; ++a) {
        ranges[a] = double(extent.hi[a]) - extent.lo[a];
        if (!std::isfinite(ranges[a]) || ranges[a] <= 0) throw std::runtime_error("Invalid field range");
    }
    const double targets[]{1e-2, 1e-3, 1e-4, 1e-5};
    const int segments[]{2, 2, 32, 64};
    for (int i = 0; i < 4; ++i)
        measure(codec, input.data(), n, ranges, targets[i], segments[i], device, profile);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
