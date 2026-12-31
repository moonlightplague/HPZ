#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace hpz {

enum class EbMode { Abs, Rel, RelMin };
enum class Mode { High, Fast };
enum class Entropy { Golomb, Token, Auto };

struct Options {
    EbMode eb_mode = EbMode::Rel;
    double eps_pos = 1e-3;
    double eps_vel = 1e-3;
    Mode mode = Mode::Fast;
    uint32_t chunk = 1u << 25;
    uint32_t tile = 4096;
    bool positions_only = false;
    std::optional<std::array<double, 6>> domain;
    bool store_order = false;
    int device = 0;
    int streams = 3;
    Entropy entropy = Entropy::Auto;

    // Preserve Token for HIGH and positions-only. The default joint FAST
    // configuration uses Golomb so it can pack directly into device memory.
    constexpr Entropy selected_entropy() const {
        if (entropy != Entropy::Auto)
            return entropy;
        return mode == Mode::Fast && !positions_only && tile == 4096 ? Entropy::Golomb : Entropy::Token;
    }
};

struct Fields {
    const float *x = nullptr, *y = nullptr, *z = nullptr;
    const float *vx = nullptr, *vy = nullptr, *vz = nullptr;
    uint64_t n = 0;
    bool on_device = false;
};

// Compression accepts finite positions and, unless positions_only is set,
// finite velocities. Values that cannot meet the bound are stored losslessly.
// FAST sorts each tile separately and accepts 1024, 2048, or 4096 rows per tile.
// Select Mode::High to sort each chunk as a whole.
std::vector<uint8_t> compress(const Fields &fields, const Options &options);

// Synchronous compression into caller-owned host memory (ordinary or pinned).
// Returns the exact byte count. Throws std::length_error before writing if
// capacity is insufficient. The destination must not overlap the input.
size_t compress_into(const Fields &fields, const Options &options, uint8_t *dst, size_t capacity);

// Borrowed device storage, valid until the compressor is reused or destroyed.
struct DeviceArchive {
    const uint8_t *data;
    size_t size;
};

// Synchronous device input and complete, download-ready HPZ output.
// Use one instance per concurrent caller. Storage grows on demand and is
// reused across calls. FAST XYZ and supported joint FAST Golomb grids use
// device packing for tile-aligned chunks.
// Other configurations may stage the archive through host memory.
class DeviceCompressor {
public:
    DeviceCompressor();
    ~DeviceCompressor();
    DeviceCompressor(const DeviceCompressor &) = delete;
    DeviceCompressor &operator=(const DeviceCompressor &) = delete;
    DeviceArchive compress(const Fields &fields, const Options &options);

private:
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
};

struct FileInfo {
    uint64_t particles;
    uint32_t chunks;
    bool positions_only;
};

FileInfo inspect(const uint8_t *buf, size_t len);

// Output arrays must have space for the requested particles. Device outputs
// use the current CUDA device. Both functions emit rows in codec order.
void decompress(const uint8_t *buf, size_t len, float *out[6], bool out_on_device);
void decompress(const uint8_t *buf, size_t len, float *out[6], bool out_on_device, int streams);
size_t decompress_chunk(const uint8_t *buf, size_t len, uint32_t chunk, float *out[6]);

// Decode into host arrays, then verify each row against the original fields
// in codec order. Throws if the original count or any position/velocity differs
// beyond the stored bound.
void decompress_verified(const uint8_t *buf, size_t len, const Fields &original, float *out[6]);
void decompress_verified(const uint8_t *buf, size_t len, const Fields &original, float *out[6], int streams);

struct FieldErrors {
    double maximum_error = 0;
    double squared_error_sum = 0;
    float minimum = std::numeric_limits<float>::infinity();
    float maximum = -std::numeric_limits<float>::infinity();
    uint64_t over_bound = 0;
};

struct VerificationStats {
    uint64_t particles = 0, position_bytes = 0, velocity_bytes = 0, metadata_bytes = 0;
    std::array<FieldErrors, 6> fields{};
};

// Verify codec-order output and measure errors against the matching original rows.
VerificationStats decompress_with_stats(const uint8_t *buf, size_t len, const Fields &original,
                                        float *out[6], int streams);

} // namespace hpz
