#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace hpz {

enum class EbMode { Abs, Rel, RelMin };
enum class Mode { High, Fast };

struct Options {
    EbMode eb_mode = EbMode::Rel;
    double eps_pos = 1e-3;
    double eps_vel = 1e-3;
    Mode mode = Mode::High;
    uint32_t chunk = 1u << 25;
    uint32_t tile = 4096;
    bool positions_only = false;
    std::optional<std::array<double, 6>> domain;
    bool store_order = false;
    int device = 0;
    int streams = 3;
};

struct Fields {
    const float *x = nullptr, *y = nullptr, *z = nullptr;
    const float *vx = nullptr, *vy = nullptr, *vz = nullptr;
    uint64_t n = 0;
    bool on_device = false;
};

// M1 supports positions_only, High mode, and finite positions. A bound that
// cannot be met by the position grid is reported as an error.
std::vector<uint8_t> compress(const Fields &fields, const Options &options);

struct FileInfo {
    uint64_t particles;
    uint32_t chunks;
};

FileInfo inspect(const uint8_t *buf, size_t len);

// Output arrays must have space for the requested particles. Device outputs
// use the current CUDA device. Both functions emit rows in codec order.
void decompress(const uint8_t *buf, size_t len, float *out[6], bool out_on_device);
size_t decompress_chunk(const uint8_t *buf, size_t len, uint32_t chunk, float *out[6]);

} // namespace hpz
