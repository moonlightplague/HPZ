#include "../src/compression_pool.hpp"
#include "hpz/hpz.hpp"

#include <cuda_profiler_api.h>

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>

namespace {

using hpz::detail::cuda_check;
using hpz::detail::DeviceBuffer;

__global__ void benchmark_compress() {}
__global__ void benchmark_decompress() {}

// Include the CPU time of every worker, including time spent inside CUDA.
double process_ms() {
    timespec time{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) != 0)
        throw std::runtime_error("Cannot read process CPU clock");
    return time.tv_sec * 1000.0 + time.tv_nsec * 1e-6;
}

class Event {
public:
    Event() { cuda_check(cudaEventCreate(&event_)); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;

    void record() { cuda_check(cudaEventRecord(event_)); }
    float milliseconds_since(const Event &first) const {
        cuda_check(cudaEventSynchronize(event_));
        float elapsed;
        cuda_check(cudaEventElapsedTime(&elapsed, first.event_, event_));
        return elapsed;
    }

private:
    cudaEvent_t event_{};
};

hpz::Options parse_mode(char **argv) {
    hpz::Options options;
    const std::string bound = argv[4], mode = argv[6], entropy = argv[7];
    if (bound == "abs")
        options.eb_mode = hpz::EbMode::Abs;
    else if (bound == "rel")
        options.eb_mode = hpz::EbMode::Rel;
    else if (bound == "rel-min")
        options.eb_mode = hpz::EbMode::RelMin;
    else
        throw std::invalid_argument("Unknown error-bound mode");

    options.eps_pos = options.eps_vel = std::stod(argv[5]);
    if (mode == "fast")
        options.mode = hpz::Mode::Fast;
    else if (mode == "high")
        options.mode = hpz::Mode::High;
    else
        throw std::invalid_argument("Unknown compression mode");
    if (entropy == "token")
        options.entropy = hpz::Entropy::Token;
    else if (entropy == "golomb")
        options.entropy = hpz::Entropy::Golomb;
    else
        throw std::invalid_argument("Unknown entropy mode");
    return options;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 8 || argc > 13) {
        std::cerr << "hpz_bench DATASET ROWS FIELDS abs|rel|rel-min EPS high|fast golomb|token "
                     "[DEVICE] [REPEATS] [device|host] [STREAMS] [api|cli]\n";
        return 1;
    }
    try {
        const std::filesystem::path dataset = argv[1];
        const uint64_t n = std::stoull(argv[2]);
        const int channels = std::stoi(argv[3]);
        const int device = argc >= 9 ? std::stoi(argv[8]) : 0;
        const int repeats = argc >= 10 ? std::stoi(argv[9]) : 5;
        const std::string location = argc >= 11 ? argv[10] : "device";
        if (location != "device" && location != "host")
            throw std::invalid_argument("Input location must be device or host");
        const bool on_device = location == "device";
        if ((channels != 3 && channels != 6) || n == 0 || n > SIZE_MAX / sizeof(float) || repeats < 1)
            throw std::invalid_argument("Invalid particle, field, or repetition count");
        hpz::Options options = parse_mode(argv);
        options.device = device;
        options.positions_only = channels == 3;
        options.streams = argc >= 12 ? std::stoi(argv[11]) : (on_device ? 1 : 3);
        const std::string entry = argc == 13 ? argv[12] : "api";
        if (entry != "api" && entry != "cli")
            throw std::invalid_argument("Compression entry point must be api or cli");
        const auto compress = entry == "api" ? hpz::compress : hpz::detail::compress_with_pool_reuse;
        cuda_check(cudaSetDevice(device));

        const char *names[] = {"xx.f32", "yy.f32", "zz.f32", "vx.f32", "vy.f32", "vz.f32"};
        std::unique_ptr<DeviceBuffer<float>> inputs[6], outputs[6];
        std::vector<float> host_input[6], host_output[6];
        const float *in[6]{};
        float *out[6]{};
        for (int axis = 0; axis < channels; ++axis) {
            const auto path = dataset / names[axis];
            std::ifstream input(path, std::ios::binary);
            std::vector<float> values(n);
            if (!input.read(reinterpret_cast<char *>(values.data()), n * sizeof(float)))
                throw std::runtime_error("Short HACC input field " + path.string());
            if (on_device) {
                inputs[axis] = std::make_unique<DeviceBuffer<float>>(n);
                outputs[axis] = std::make_unique<DeviceBuffer<float>>(n);
                inputs[axis]->upload(values.data(), n);
                in[axis] = inputs[axis]->get();
                out[axis] = outputs[axis]->get();
            } else {
                host_input[axis] = std::move(values);
                host_output[axis].resize(n);
                in[axis] = host_input[axis].data();
                out[axis] = host_output[axis].data();
            }
        }

        const hpz::Fields fields{in[0], in[1], in[2], in[3], in[4], in[5], n, on_device};
        {
            const auto warm = compress(fields, options);
            hpz::decompress(warm.data(), warm.size(), out, on_device, options.streams);
        }

        using Clock = std::chrono::steady_clock;
        using Milliseconds = std::chrono::duration<double, std::milli>;
        Event before, after;
        cuda_check(cudaProfilerStart());
        std::cout << "{\"particles\":" << n << ",\"raw_bytes\":" << n * channels * sizeof(float)
                  << ",\"location\":\"" << location << "\",\"streams\":" << options.streams
                  << ",\"entry_point\":\"" << entry << "\",\"pool_target_bytes\":"
                  << (entry == "cli" ? hpz::detail::cli_pool_threshold(fields, options) : 0)
                  << ",\"timing\":\"" << (on_device ? "cuda_event_api_span" : "host_end_to_end") << "\",\"samples\":[";
        for (int sample = 0; sample < repeats; ++sample) {
            benchmark_compress<<<1, 1>>>();
            before.record();
            const double compress_start_cpu = process_ms();
            const auto start = Clock::now();
            const auto encoded = compress(fields, options);
            const auto compressed = Clock::now();
            const double compress_cpu = process_ms() - compress_start_cpu;
            after.record();
            const double compression = on_device ? after.milliseconds_since(before) :
                                                    Milliseconds(compressed - start).count();

            benchmark_decompress<<<1, 1>>>();
            before.record();
            const double decompress_start_cpu = process_ms();
            const auto decode_start = Clock::now();
            hpz::decompress(encoded.data(), encoded.size(), out, on_device, options.streams);
            const auto decoded = Clock::now();
            const double decompress_cpu = process_ms() - decompress_start_cpu;
            after.record();
            const double decompression = on_device ? after.milliseconds_since(before) :
                                                      Milliseconds(decoded - decode_start).count();
            if (sample)
                std::cout << ',';
            std::cout << "{\"compress_ms\":" << compression << ",\"decompress_ms\":" << decompression
                      << ",\"compress_cpu_ms\":" << compress_cpu << ",\"decompress_cpu_ms\":" << decompress_cpu
                      << ",\"compress_wall_ms\":" << Milliseconds(compressed - start).count()
                      << ",\"decompress_wall_ms\":" << Milliseconds(decoded - decode_start).count()
                      << ",\"compressed_bytes\":" << encoded.size() << '}';
        }
        cuda_check(cudaProfilerStop());
        std::cout << "]}\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
