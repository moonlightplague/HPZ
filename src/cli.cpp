#include "compression_pool.hpp"

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
constexpr const char *field_names[] = {"xx.f32", "yy.f32", "zz.f32", "vx.f32", "vy.f32", "vz.f32"};

void usage(std::ostream &out) {
    out << "hpz -x -i INPUT -o FILE [-m abs|rel|rel-min] [-e BOUND] [-E VELOCITY_BOUND] [--entropy golomb|token]\n"
           "       [--pos-only] [--local-offsets] [--fast|--high] [--tile SIZE] [--chunk PARTICLES] [--domain LO,HI,LO,HI,LO,HI] [--device N] [--streams N]\n"
           "hpz -d -i FILE -o DIRECTORY [-v ORIGINAL [--stats FILE]] [--device N] [--streams N]\n"
           "Compression defaults to FAST with Token entropy. Use --high for chunk-wide sorting.\n"
           "--tile applies to FAST mode. Use --entropy golomb to select Golomb.\n"
           "Input is a directory of float32 fields or an interleaved float32 file.\n"
           "Interleaved records contain XYZ VX VY VZ, or XYZ with --pos-only.\n";
}

class MappedFile {
public:
    explicit MappedFile(const fs::path &path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            fail(path, errno);
        struct stat info {};
        if (fstat(fd, &info) < 0) {
            const int error = errno;
            close(fd);
            fail(path, error);
        }
        if (!S_ISREG(info.st_mode) || info.st_size < 0 || uint64_t(info.st_size) > SIZE_MAX) {
            close(fd);
            throw std::runtime_error("Expected an addressable regular file at " + path.string());
        }
        size_ = static_cast<size_t>(info.st_size);
        if (size_)
            data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        const int error = errno;
        close(fd);
        if (data_ == MAP_FAILED)
            fail(path, error);
    }

    ~MappedFile() {
        if (size_)
            munmap(data_, size_);
    }
    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;

    const uint8_t *bytes() const { return static_cast<const uint8_t *>(data_); }
    const float *floats() const { return static_cast<const float *>(data_); }
    size_t size() const { return size_; }

private:
    [[noreturn]] static void fail(const fs::path &path, int error) {
        throw std::runtime_error(path.string() + ": " + std::strerror(error));
    }

    void *data_ = nullptr;
    size_t size_ = 0;
};

void write_file(const fs::path &path, const void *data, size_t bytes) {
    std::ofstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open " + path.string() + " for writing");
    if (bytes)
        file.write(static_cast<const char *>(data), bytes);
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write " + path.string());
}

double number(const std::string &value) {
    size_t end;
    const double result = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(result))
        throw std::invalid_argument("Expected a finite number, received " + value);
    return result;
}

unsigned integer(const std::string &value, unsigned maximum) {
    size_t end;
    const auto result = std::stoull(value, &end);
    if (end != value.size() || result > maximum || value.front() == '-')
        throw std::invalid_argument("Integer out of range: " + value);
    return static_cast<unsigned>(result);
}

std::array<double, 6> parse_domain(const std::string &arg) {
    std::array<double, 6> result;
    size_t start = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        const size_t comma = arg.find(',', start);
        if ((comma == std::string::npos) != (i == result.size() - 1))
            throw std::invalid_argument("Domain requires six comma-separated values");
        result[i] = number(arg.substr(start, comma - start));
        start = comma + 1;
    }
    return result;
}

struct Command {
    hpz::Options options;
    fs::path input, output, original, stats;
    std::optional<double> velocity_bound;
    bool compress = false, decompress = false, encoding_options = false, tile_selected = false;
};

Command parse(int argc, char **argv) {
    Command command;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&] {
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + arg);
            return std::string(argv[i]);
        };

        if (arg == "-x")
            command.compress = true;
        else if (arg == "-d")
            command.decompress = true;
        else if (arg == "-i")
            command.input = value();
        else if (arg == "-o")
            command.output = value();
        else if (arg == "--device")
            command.options.device = integer(value(), INT32_MAX);
        else if (arg == "--streams")
            command.options.streams = integer(value(), INT32_MAX);
        else if (arg == "-v")
            command.original = value();
        else if (arg == "--stats")
            command.stats = value();
        else if (arg == "--pos-only") {
            command.encoding_options = true;
            command.options.positions_only = true;
        } else if (arg == "-m") {
            command.encoding_options = true;
            const std::string mode = value();
            if (mode == "abs")
                command.options.eb_mode = hpz::EbMode::Abs;
            else if (mode == "rel")
                command.options.eb_mode = hpz::EbMode::Rel;
            else if (mode == "rel-min")
                command.options.eb_mode = hpz::EbMode::RelMin;
            else
                throw std::invalid_argument("Unknown error-bound mode: " + mode);
        } else if (arg == "-e") {
            command.encoding_options = true;
            command.options.eps_pos = number(value());
        } else if (arg == "-E") {
            command.encoding_options = true;
            command.velocity_bound = number(value());
        } else if (arg == "--entropy") {
            command.encoding_options = true;
            const std::string entropy = value();
            if (entropy == "golomb")
                command.options.entropy = hpz::Entropy::Golomb;
            else if (entropy == "token")
                command.options.entropy = hpz::Entropy::Token;
            else
                throw std::invalid_argument("Entropy mode must be golomb or token");
        } else if (arg == "--fast" || arg == "--high") {
            command.encoding_options = true;
            command.options.mode = arg == "--high" ? hpz::Mode::High : hpz::Mode::Fast;
        } else if (arg == "--local-offsets") {
            command.encoding_options = true;
            command.options.local_offsets = true;
        } else if (arg == "--tile") {
            command.encoding_options = true;
            command.tile_selected = true;
            command.options.tile = integer(value(), UINT32_MAX);
        } else if (arg == "--chunk") {
            command.encoding_options = true;
            command.options.chunk = integer(value(), UINT32_MAX);
        } else if (arg == "--domain") {
            command.encoding_options = true;
            command.options.domain = parse_domain(value());
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }
    if (command.compress == command.decompress || command.input.empty() || command.output.empty())
        throw std::invalid_argument("Select -x or -d and provide both -i and -o");
    if (command.decompress && command.encoding_options)
        throw std::invalid_argument("Compression options require -x");
    if (command.compress && !command.original.empty())
        throw std::invalid_argument("Verification requires -d");
    if (!command.stats.empty() && (!command.decompress || command.original.empty()))
        throw std::invalid_argument("--stats requires -d and -v");
    if (command.velocity_bound && command.options.positions_only)
        throw std::invalid_argument("-E requires velocity fields");
    if (command.tile_selected && command.options.mode != hpz::Mode::Fast)
        throw std::invalid_argument("--tile requires FAST mode");
    command.options.eps_vel = command.velocity_bound.value_or(command.options.eps_pos);
    return command;
}

class ParticleInput {
public:
    ParticleInput(const fs::path &path, bool positions_only) {
        const int channels = positions_only ? 3 : 6;
        if (fs::is_directory(path)) {
            for (int axis = 0; axis < channels; ++axis) {
                mapped_[axis].emplace(path / field_names[axis]);
                if (mapped_[axis]->size() % sizeof(float) || mapped_[axis]->size() != mapped_[0]->size())
                    throw std::runtime_error("Particle fields must have equal sizes in float32 values");
                fields_[axis] = mapped_[axis]->floats();
            }
            n_ = mapped_[0]->size() / sizeof(float);
            return;
        }

        const MappedFile source(path);
        if (source.size() % (channels * sizeof(float)))
            throw std::runtime_error("Interleaved input must contain whole float32 particle records");
        n_ = source.size() / (channels * sizeof(float));
        for (int axis = 0; axis < channels; ++axis) {
            columns_[axis].resize(n_);
            for (size_t i = 0; i < n_; ++i)
                columns_[axis][i] = source.floats()[i * channels + axis];
            fields_[axis] = columns_[axis].data();
        }
    }

    hpz::Fields view() const {
        return {fields_[0], fields_[1], fields_[2], fields_[3], fields_[4], fields_[5], n_};
    }

private:
    std::optional<MappedFile> mapped_[6];
    std::vector<float> columns_[6];
    const float *fields_[6]{};
    size_t n_ = 0;
};

void compress_particles(const Command &command) {
    auto options = command.options;
    if (!options.positions_only && !command.velocity_bound && fs::is_directory(command.input)) {
        options.positions_only = !fs::exists(command.input / field_names[3]) &&
                                 !fs::exists(command.input / field_names[4]) &&
                                 !fs::exists(command.input / field_names[5]);
    }

    const ParticleInput source(command.input, options.positions_only);
    const hpz::Fields fields = source.view();
    const auto file = hpz::detail::compress_with_pool_reuse(fields, options);
    write_file(command.output, file.data(), file.size());
    const int channels = options.positions_only ? 3 : 6;
    const double raw_bytes = double(fields.n) * (channels * sizeof(float));
    std::cout << fields.n << " particles, " << file.size() << " bytes, "
              << std::fixed << std::setprecision(2) << raw_bytes / file.size() << "x compression\n";
}

void write_stats(const fs::path &path, const hpz::VerificationStats &stats, int channels) {
    std::ofstream output(path);
    if (!output)
        throw std::runtime_error("Cannot open " + path.string() + " for writing");
    const char *names[] = {"x", "y", "z", "vx", "vy", "vz"};
    auto number = [&](double value) {
        if (std::isfinite(value))
            output << value;
        else
            output << "null";
    };

    output << std::setprecision(17)
           << "{\n  \"particles\": " << stats.particles
           << ",\n  \"position_bytes\": " << stats.position_bytes
           << ",\n  \"velocity_bytes\": " << stats.velocity_bytes
           << ",\n  \"metadata_bytes\": " << stats.metadata_bytes
           << ",\n  \"fields\": {";
    for (int axis = 0; axis < channels; ++axis) {
        const auto &field = stats.fields[axis];
        const double mse = stats.particles ? field.squared_error_sum / stats.particles : 0;
        const double range = double(field.maximum) - field.minimum;
        if (axis)
            output << ',';
        output << "\n    \"" << names[axis] << "\": {\"max_error\": " << field.maximum_error
               << ", \"over_bound\": " << field.over_bound << ", \"mse\": " << mse << ", \"psnr_db\": ";
        number(mse > 0 && range > 0 ? 20 * std::log10(range) - 10 * std::log10(mse) :
               std::numeric_limits<double>::infinity());
        output << ", \"minimum\": ";
        number(field.minimum);
        output << ", \"maximum\": ";
        number(field.maximum);
        output << '}';
    }
    output << "\n  }\n}\n";
    output.close();
    if (!output)
        throw std::runtime_error("Cannot write " + path.string());
}

void decompress_particles(const Command &command) {
    const MappedFile file(command.input);
    const auto info = hpz::inspect(file.bytes(), file.size());
    if (info.particles > SIZE_MAX / sizeof(float))
        throw std::runtime_error("Output is too large for this process");
    if (info.particles) {
        const auto error = cudaSetDevice(command.options.device);
        if (error != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(error));
    }

    const int channels = info.positions_only ? 3 : 6;
    std::vector<float> columns[6];
    float *out[6]{};
    for (int axis = 0; axis < channels; ++axis) {
        columns[axis].resize(info.particles);
        out[axis] = columns[axis].data();
    }
    if (command.original.empty()) {
        hpz::decompress(file.bytes(), file.size(), out, false, command.options.streams);
    } else {
        const ParticleInput original(command.original, info.positions_only);
        if (command.stats.empty()) {
            hpz::decompress_verified(file.bytes(), file.size(), original.view(), out, command.options.streams);
        } else {
            const auto stats = hpz::decompress_with_stats(file.bytes(), file.size(), original.view(),
                                                          out, command.options.streams);
            write_stats(command.stats, stats, channels);
        }
    }
    fs::create_directories(command.output);
    for (int axis = 0; axis < channels; ++axis)
        write_file(command.output / field_names[axis], out[axis], columns[axis].size() * sizeof(float));
    std::cout << info.particles << " particles decoded";
    if (!command.original.empty())
        std::cout << " and verified";
    std::cout << '\n';
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        usage(std::cout);
        return 0;
    }
    try {
        const Command command = parse(argc, argv);
        if (command.compress)
            compress_particles(command);
        else
            decompress_particles(command);
    } catch (const std::exception &error) {
        std::cerr << "hpz: " << error.what() << '\n';
        return 1;
    }
}
