#pragma once

#include "cuda_util.cuh"
#include "extent.hpp"
#include "velocity_quantization.cuh"
#include "../morton.cuh"

#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace hpz::hpg_detail {

__device__ inline uint32_t ordered_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

struct OrderedRange {
    uint32_t lo = UINT32_MAX, hi = 0;
};

struct MergeRanges {
    __device__ OrderedRange operator()(OrderedRange a, OrderedRange b) const {
        return {min(a.lo, b.lo), max(a.hi, b.hi)};
    }
};

__device__ inline OrderedRange include_value(OrderedRange range, float value) {
    const uint32_t bits = ordered_bits(value);
    return MergeRanges{}(range, {bits, bits});
}

template<int First, int Last, bool Aligned>
__global__ void range_kernel(Channels<const float> input, uint32_t n, uint32_t *range) {
    using Reduce = cub::BlockReduce<OrderedRange, threads>;
    __shared__ typename Reduce::TempStorage storage;
    OrderedRange local[Last - First]{};
    const uint32_t start = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = blockDim.x * gridDim.x;
    if constexpr (Aligned) {
        for (uint32_t i = start; i < n / 4; i += stride) {
#pragma unroll
            for (int axis = First; axis < Last; ++axis) {
                const float4 data = reinterpret_cast<const float4 *>(input.data[axis])[i];
                auto &extrema = local[axis - First];
                extrema = include_value(extrema, data.x);
                extrema = include_value(extrema, data.y);
                extrema = include_value(extrema, data.z);
                extrema = include_value(extrema, data.w);
            }
        }
        if (start < n % 4) {
#pragma unroll
            for (int axis = First; axis < Last; ++axis)
                local[axis - First] = include_value(local[axis - First], input.data[axis][n / 4 * 4 + start]);
        }
    } else {
        for (uint32_t i = start; i < n; i += stride) {
#pragma unroll
            for (int axis = First; axis < Last; ++axis)
                local[axis - First] = include_value(local[axis - First], input.data[axis][i]);
        }
    }

#pragma unroll
    for (int axis = First; axis < Last; ++axis) {
        const auto reduced = Reduce(storage).Reduce(local[axis - First], MergeRanges{});
        if (threadIdx.x == 0) {
            // Complementing the lower key reverses its order. Both
            // reductions can now start at zero without a host upload.
            atomicMax(range + 2 * axis, ~reduced.lo);
            atomicMax(range + 2 * axis + 1, reduced.hi);
        }
        __syncthreads();
    }
}

__device__ inline float reconstruct_position(uint32_t cell, PositionParams params, int axis) {
    return params.step[axis] == 0 ? params.lo[axis] :
           __fmaf_rn(static_cast<float>(cell) + 0.5f, params.step[axis], params.lo[axis]);
}

__device__ inline bool position_within_bound(float value, uint32_t cell, PositionParams params, int axis) {
    return within_float_bound(value, reconstruct_position(cell, params, axis), params.bound[axis]);
}

__device__ inline uint32_t quantize_position(float value, PositionParams params, int axis, bool &in_bound) {
    if (params.step[axis] == 0) {
        in_bound = position_within_bound(value, 0, params, axis);
        return 0;
    }
    const float relative = value - params.lo[axis];
    const float position = isfinite(relative) && isfinite(params.inv[axis]) ?
        __fmaf_rn(relative, params.inv[axis], 0.0f) :
        static_cast<float>((double(value) - params.lo[axis]) / params.step[axis]);
    const uint32_t cell = __float2uint_rd(fminf(position, float(params.cmax[axis])));
    if (position_within_bound(value, cell, params, axis))
        return cell;
    if (cell > 0 && position_within_bound(value, cell - 1, params, axis))
        return cell - 1;
    if (cell < params.cmax[axis] && position_within_bound(value, cell + 1, params, axis))
        return cell + 1;
    in_bound = false;
    return isfinite(reconstruct_position(cell, params, axis)) ? cell : 0;
}

constexpr uint32_t invalid_input = 1;
constexpr uint32_t needs_exceptions = 2;

struct QuantizedParticle {
    uint64_t key;
    uint8_t exceptions;
    bool invalid;
};

template<class Key, bool HasVelocity>
__device__ inline QuantizedParticle quantize_particle(Channels<const float> input, uint32_t i,
                                                       const Extent &grid, PositionParams position,
                                                       VelocityParams velocity) {
    uint32_t cell[3]{};
    uint8_t exceptions = 0;
    bool invalid = false;
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const float value = input.data[axis][i];
        if (!isfinite(value) || value < position.lo[axis] || value > grid.hi[axis]) {
            invalid = true;
        } else {
            bool in_bound = true;
            cell[axis] = quantize_position(value, position, axis, in_bound);
            exceptions |= (uint8_t(!in_bound) << axis);
        }
    }
    Key key;
    if constexpr (sizeof(Key) == 4)
        key = ::hpz::detail::morton32(cell[0], cell[1], cell[2]);
    else
        key = ::hpz::detail::morton(cell[0], cell[1], cell[2]);
    if constexpr (HasVelocity) {
        QuantizedVelocity q{};
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            const float value = input.data[axis + 3][i];
            if (!isfinite(value)) {
                invalid = true;
            } else {
                bool in_bound = true;
                q.axes[axis] = quantize_velocity(value, velocity, axis, in_bound);
                exceptions |= (uint8_t(!in_bound) << (axis + 3));
            }
        }
        key = (key << velocity.key_bits) | (velocity_key(q, velocity) >> velocity.shift);
    }
    return {key, exceptions, invalid};
}

} // namespace hpz::hpg_detail
