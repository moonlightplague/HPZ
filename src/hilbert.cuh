#pragma once

#include "morton.cuh"

namespace hpz::detail {

// Skilling's 3-D transpose. Components are interleaved from Z to X.
struct HilbertCoordinates {
    uint32_t axes[3];
};

__host__ __device__ inline uint64_t hilbert(HilbertCoordinates point, int bits) {
    if (!bits)
        return 0;
    auto &x = point.axes;
    const uint32_t top = 1u << (bits - 1);
    for (uint32_t bit = top; bit > 1; bit >>= 1) {
        const uint32_t mask = bit - 1;
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            const uint32_t invert = (x[axis] & bit) ? mask : 0;
            const uint32_t exchange = (x[0] ^ x[axis]) & (mask ^ invert);
            x[0] ^= invert ^ exchange;
            x[axis] ^= exchange;
        }
    }
    x[1] ^= x[0];
    x[2] ^= x[1];
#ifdef HPZ_ABLATION_HILBERT_LOOP
    uint32_t gray = 0;
    for (uint32_t bit = top; bit > 1; bit >>= 1) {
        if (x[2] & bit)
            gray ^= bit - 1;
    }
#else
    // Each mask bit is the XOR of the more significant coordinate bits.
    uint32_t gray = x[2] >> 1;
    gray ^= gray >> 1;
    gray ^= gray >> 2;
    gray ^= gray >> 4;
    gray ^= gray >> 8;
    gray ^= gray >> 16;
#endif
    return morton(x[2] ^ gray, x[1] ^ gray, x[0] ^ gray);
}

__host__ __device__ inline HilbertCoordinates inverse_hilbert(uint64_t key, int bits) {
    HilbertCoordinates point{{compact_bits(key >> 2), compact_bits(key >> 1), compact_bits(key)}};
    auto &x = point.axes;
    const uint32_t gray = x[2] >> 1;
    x[2] ^= x[1];
    x[1] ^= x[0];
    x[0] ^= gray;
    for (uint32_t bit = 2; bit < (1u << bits); bit <<= 1) {
        const uint32_t mask = bit - 1;
#pragma unroll
        for (int axis = 2; axis >= 0; --axis) {
            const uint32_t invert = (x[axis] & bit) ? mask : 0;
            const uint32_t exchange = (x[0] ^ x[axis]) & (mask ^ invert);
            x[0] ^= invert ^ exchange;
            x[axis] ^= exchange;
        }
    }
    return point;
}

} // namespace hpz::detail
