#include "extent.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace hpz::detail {
namespace {

float ordered_to_float(uint32_t key) {
    const uint32_t bits = key >> 31 ? key ^ 0x80000000u : ~key;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

using OrderedRange = std::pair<uint32_t, uint32_t>;
using OrderedExtent = std::array<OrderedRange, 6>;

// Let GCC vectorize unsigned min/max with AVX2 on supported CPUs while
// retaining a baseline implementation for older hosts.
// GCC's instrumented resolver can run before ThreadSanitizer initializes.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 7 && defined(__x86_64__) && \
    defined(__GLIBC__) && !defined(__SANITIZE_THREAD__)
__attribute__((target_clones("avx2", "default")))
#endif
OrderedRange field_extent(const float *values, uint64_t count) {
    uint32_t lower = UINT32_MAX;
    uint32_t upper = 0;
    // Match the CUDA range scan, including signed zero and nonfinite values.
    for (uint64_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        const uint32_t key = bits >> 31 ? ~bits : bits | 0x80000000u;
        lower = std::min(lower, key);
        upper = std::max(upper, key);
    }
    return {lower, upper};
}

} // namespace

Extent measure_host_extent(const Fields &fields, int first, int channels) {
    const float *columns[] = {fields.x, fields.y, fields.z, fields.vx, fields.vy, fields.vz};
    OrderedExtent ranges{};
    for (int axis = first; axis < channels; ++axis)
        ranges[axis] = field_extent(columns[axis], fields.n);

    Extent extent;
    for (int axis = first; axis < channels; ++axis) {
        const auto [lower, upper] = ranges[axis];
        const float lo = ordered_to_float(lower);
        const float hi = ordered_to_float(upper);
        if (!std::isfinite(lo) || !std::isfinite(hi))
            throw std::invalid_argument("Particle fields must contain finite values");
        extent.lo[axis] = lo;
        extent.hi[axis] = hi;
    }
    return extent;
}

} // namespace hpz::detail
