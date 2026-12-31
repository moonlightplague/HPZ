#pragma once

#include "cuda_util.cuh"
#include "hpz/hpz.hpp"

#include <algorithm>

namespace hpz::detail {

constexpr uint64_t recommended_pool_threshold(uint64_t particles, uint32_t chunk) {
    const uint64_t rows = std::min<uint64_t>(particles, chunk);
    if (rows == 0)
        return 0;

    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t alignment = 32 * mib;
    const uint64_t bytes = std::max({alignment, 16 * rows, std::min(32 * rows, 128 * mib)});
    return (bytes + alignment - 1) / alignment * alignment;
}

// Limit pool policy changes to application entry points that own the CUDA workload.
class CompressionPoolScope {
public:
    CompressionPoolScope(int device, uint64_t threshold) {
        if (threshold == 0)
            return;
        cuda_check(cudaDeviceGetMemPool(&pool_, device));
        cuda_check(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &previous_));
        if (threshold > previous_) {
            cuda_check(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &threshold));
            changed_ = true;
        }
    }

    ~CompressionPoolScope() {
        if (changed_)
            cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &previous_);
    }

    CompressionPoolScope(const CompressionPoolScope &) = delete;
    CompressionPoolScope &operator=(const CompressionPoolScope &) = delete;

private:
    cudaMemPool_t pool_{};
    uint64_t previous_{};
    bool changed_ = false;
};

inline uint64_t cli_pool_threshold(const Fields &fields, const Options &options) {
    const bool single_worker = options.streams == 1 ||
                               (options.streams > 1 && fields.n <= options.chunk);
    const bool enable = single_worker && options.mode == Mode::Fast &&
                        options.entropy != Entropy::Golomb && !options.positions_only && options.tile == 4096;
    return enable ? recommended_pool_threshold(fields.n, options.chunk) : 0;
}

inline std::vector<uint8_t> compress_with_pool_reuse(const Fields &fields, const Options &options) {
    const CompressionPoolScope pool(options.device, cli_pool_threshold(fields, options));
    return compress(fields, options);
}

} // namespace hpz::detail
