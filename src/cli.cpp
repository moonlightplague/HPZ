#include "hpz/hpz.hpp"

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
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
constexpr const char *field_names[] = {"xx.f32", "yy.f32", "zz.f32"};

void usage(std::ostream &out) {
    out << "hpz -x -i INPUT -o FILE [-m abs|rel|rel-min] [-e BOUND]\n"
           "       [--pos-only] [--chunk PARTICLES] [--domain LO,HI,LO,HI,LO,HI] [--device N]\n"
           "hpz -d -i FILE -o DIRECTORY [--device N]\n"
           "INPUT is a directory containing xx.f32, yy.f32, zz.f32 or a file\n"
           "containing interleaved float32 XYZ triples. Output rows are in codec order.\n";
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
    fs::path input, output;
    bool compress = false, decompress = false, encoding_options = false;
};

Command parse(int argc, char **argv) {
    Command command;
    command.options.positions_only = true;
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
        else if (arg == "--pos-only")
            command.encoding_options = true;
        else if (arg == "-m") {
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
    return command;
}

void compress_positions(const Command &command) {
    auto encode = [&](const hpz::Fields &fields) {
        const auto file = hpz::compress(fields, command.options);
        write_file(command.output, file.data(), file.size());
        const double raw_bytes = double(fields.n) * (3 * sizeof(float));
        std::cout << fields.n << " particles, " << file.size() << " bytes, "
                  << std::fixed << std::setprecision(2) << raw_bytes / file.size() << "x compression\n";
    };

    if (fs::is_directory(command.input)) {
        const MappedFile x(command.input / field_names[0]);
        const MappedFile y(command.input / field_names[1]);
        const MappedFile z(command.input / field_names[2]);
        if (x.size() != y.size() || x.size() != z.size() || x.size() % sizeof(float))
            throw std::runtime_error("Position fields must have equal sizes in float32 values");
        encode({x.floats(), y.floats(), z.floats(), nullptr, nullptr, nullptr, x.size() / sizeof(float)});
        return;
    }

    const MappedFile source(command.input);
    if (source.size() % (3 * sizeof(float)))
        throw std::runtime_error("Interleaved input must contain whole float32 XYZ triples");
    const size_t n = source.size() / (3 * sizeof(float));
    std::vector<float> xyz[3];
    for (int axis = 0; axis < 3; ++axis) {
        xyz[axis].resize(n);
        for (size_t i = 0; i < n; ++i)
            xyz[axis][i] = source.floats()[3 * i + axis];
    }
    encode({xyz[0].data(), xyz[1].data(), xyz[2].data(), nullptr, nullptr, nullptr, n});
}

void decompress_positions(const Command &command) {
    const MappedFile file(command.input);
    const auto info = hpz::inspect(file.bytes(), file.size());
    if (info.particles > SIZE_MAX / sizeof(float))
        throw std::runtime_error("Output is too large for this process");
    if (info.particles) {
        const auto error = cudaSetDevice(command.options.device);
        if (error != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(error));
    }

    std::vector<float> xyz[3];
    for (auto &axis : xyz)
        axis.resize(info.particles);
    float *out[6] = {xyz[0].data(), xyz[1].data(), xyz[2].data()};
    hpz::decompress(file.bytes(), file.size(), out, false);
    fs::create_directories(command.output);
    for (int axis = 0; axis < 3; ++axis)
        write_file(command.output / field_names[axis], xyz[axis].data(), xyz[axis].size() * sizeof(float));
    std::cout << info.particles << " particles decoded\n";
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
            compress_positions(command);
        else
            decompress_positions(command);
    } catch (const std::exception &error) {
        std::cerr << "hpz: " << error.what() << '\n';
        return 1;
    }
}
