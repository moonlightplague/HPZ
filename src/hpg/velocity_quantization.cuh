#pragma once

#include "hilbert.cuh"
#include "internal.hpp"

#include <cuda_runtime.h>

namespace hpz::hpg_detail {

struct QuantizedVelocity {
    int32_t axes[3];
};

__device__ inline float reconstruct_velocity(int32_t value, float step) {
    return __fmul_rn(static_cast<float>(value), step);
}

// The upward-rounded difference is at most a float32 bound exactly when the
// true difference is at most that bound.
__device__ inline bool within_float_bound(float value, float reconstructed, float bound) {
    return __fsub_ru(fmaxf(value, reconstructed), fminf(value, reconstructed)) <= bound;
}

__device__ inline bool velocity_within_bound(float value, int32_t q, VelocityParams params, int axis) {
    return within_float_bound(value, reconstruct_velocity(q, params.step[axis]), params.bound[axis]);
}

__device__ inline int32_t quantize_velocity(float value, VelocityParams params, int axis, bool &in_bound) {
    const float step = params.step[axis];
    if (step == 0) {
        in_bound = fabsf(value) <= params.bound[axis];
        return 0;
    }

    const int32_t lo = max(int32_t(INT16_MIN), -params.offset[axis]);
    const int32_t hi = min(int32_t(INT16_MAX), int32_t((1u << params.bits) - 1) - params.offset[axis]);
    const float scaled = isfinite(params.inv[axis]) ? __fmul_rn(value, params.inv[axis]) :
                         static_cast<float>(double(value) / step);
    const int32_t q = __float2int_rn(fmaxf(float(lo), fminf(float(hi), scaled)));
    if (velocity_within_bound(value, q, params, axis))
        return q;
    if (q > lo && velocity_within_bound(value, q - 1, params, axis))
        return q - 1;
    if (q < hi && velocity_within_bound(value, q + 1, params, axis))
        return q + 1;
    in_bound = false;
    return isfinite(reconstruct_velocity(q, step)) ? q : max(lo, min(hi, 0));
}

__device__ inline uint64_t velocity_key(QuantizedVelocity q, VelocityParams params) {
    HilbertCoordinates point;
    for (int axis = 0; axis < 3; ++axis)
        point.axes[axis] = q.axes[axis] + params.offset[axis];
    return hilbert(point, params.bits);
}

__device__ inline QuantizedVelocity velocity_from_key(uint64_t key, VelocityParams params) {
    const auto point = inverse_hilbert(key, params.bits);
    QuantizedVelocity q;
    for (int axis = 0; axis < 3; ++axis)
        q.axes[axis] = static_cast<int32_t>(point.axes[axis]) - params.offset[axis];
    return q;
}

__device__ inline bool valid_velocity(QuantizedVelocity q, VelocityParams params) {
    for (int axis = 0; axis < 3; ++axis) {
        if (q.axes[axis] < INT16_MIN || q.axes[axis] > INT16_MAX ||
            q.axes[axis] + params.offset[axis] < 0 ||
            q.axes[axis] + params.offset[axis] >= (1 << params.bits) ||
            (params.step[axis] == 0 && q.axes[axis] != 0) ||
            !isfinite(reconstruct_velocity(q.axes[axis], params.step[axis])))
            return false;
    }
    return true;
}

__host__ __device__ inline uint32_t zigzag(int32_t value) {
    return (static_cast<uint32_t>(value) << 1) ^ (value < 0 ? UINT32_MAX : 0);
}

__host__ __device__ inline int32_t unzigzag(uint32_t value) {
    return static_cast<int32_t>(value >> 1) ^ -static_cast<int32_t>(value & 1);
}

} // namespace hpz::hpg_detail
