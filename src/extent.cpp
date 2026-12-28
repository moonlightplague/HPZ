#include "extent.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <stdexcept>

namespace hpz::detail {
namespace {

float ordered_to_float(uint32_t key) {
    const uint32_t bits = key >> 31 ? key ^ 0x80000000u : ~key;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::pair<float, float> field_extent(const float *values, uint64_t count) {
    uint32_t lower = UINT32_MAX;
    uint32_t upper = 0;
    // Match the CUDA range scan, including signed zero and nonfinite values.
#ifdef _OPENMP
#pragma omp simd reduction(min:lower) reduction(max:upper)
#endif
    for (uint64_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        const uint32_t key = bits >> 31 ? ~bits : bits | 0x80000000u;
        lower = std::min(lower, key);
        upper = std::max(upper, key);
    }
    return {ordered_to_float(lower), ordered_to_float(upper)};
}

} // namespace

Extent measure_host_extent(const Fields &fields, int first, int channels) {
    const float *columns[] = {fields.x, fields.y, fields.z, fields.vx, fields.vy, fields.vz};
    std::future<std::pair<float, float>> pending[6];
    for (int axis = first; axis < channels; ++axis)
        pending[axis] = std::async(std::launch::async | std::launch::deferred, field_extent, columns[axis], fields.n);

    Extent extent;
    for (int axis = first; axis < channels; ++axis) {
        const auto [lo, hi] = pending[axis].get();
        if (!std::isfinite(lo) || !std::isfinite(hi))
            throw std::invalid_argument("Particle fields must contain finite values");
        extent.lo[axis] = lo;
        extent.hi[axis] = hi;
    }
    return extent;
}

} // namespace hpz::detail
