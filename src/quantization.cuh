#pragma once

#include "cuda_util.cuh"
#include "extent.hpp"
#include "velocity_quantization.cuh"

#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <limits>

namespace hpz::detail {

class InputChunk {
public:
    InputChunk(const Fields &fields, uint64_t offset, size_t count, int channels) {
        const float *input[] = {fields.x, fields.y, fields.z, fields.vx, fields.vy, fields.vz};
        if (fields.on_device) {
            for (int axis = 0; axis < channels; ++axis)
                fields_.data[axis] = input[axis] + offset;
            return;
        }

        const size_t bytes = count * sizeof(float);
        auto *device = static_cast<float *>(execution_stream->input_buffer(bytes * channels));
        for (int axis = 0; axis < channels; ++axis) {
            fields_.data[axis] = device + count * axis;
            cuda_check(cudaMemcpyAsync(device + count * axis, input[axis] + offset, bytes,
                                       cudaMemcpyHostToDevice, cuda_stream()));
        }
    }

    Channels<const float> view() const { return fields_; }

    Fields device_fields(size_t count) const {
        const auto &p = fields_.data;
        return {p[0], p[1], p[2], p[3], p[4], p[5], count, true};
    }

private:
    Channels<const float> fields_;
};

__device__ inline uint32_t ordered_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

__device__ inline float ordered_float(uint32_t ordered) {
    return __uint_as_float(ordered & 0x80000000u ? ordered & 0x7fffffffu : ~ordered);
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

template<int First, int Last>
void launch_range(Channels<const float> input, uint32_t n, uint32_t *range) {
    bool aligned = true;
    for (int axis = First; axis < Last; ++axis)
        aligned &= (reinterpret_cast<uintptr_t>(input.data[axis]) % alignof(float4)) == 0;
    if (aligned) {
        range_kernel<First, Last, true><<<grid_size((n + 3) / 4), threads, 0, cuda_stream()>>>(input, n, range);
    } else {
        range_kernel<First, Last, false><<<grid_size(n), threads, 0, cuda_stream()>>>(input, n, range);
    }
    cuda_check(cudaGetLastError());
}

inline void measure_extent(const Fields &fields, uint32_t chunk_size, int first, int channels,
                           uint32_t *range) {
    cuda_zero(range, 12 * sizeof(uint32_t));
    for (uint64_t offset = 0; offset < fields.n; offset += chunk_size) {
        const uint32_t n = std::min<uint64_t>(fields.n - offset, chunk_size);
        const InputChunk input(fields, offset, n, channels);
        if (first == 3)
            launch_range<3, 6>(input.view(), n, range);
        else if (channels == 3)
            launch_range<0, 3>(input.view(), n, range);
        else
            launch_range<0, 6>(input.view(), n, range);
    }
}

inline void apply_domain(Extent &extent, const std::array<double, 6> &domain) {
    for (int axis = 0; axis < 3; ++axis) {
        extent.lo[axis] = static_cast<float>(domain[2 * axis]);
        extent.hi[axis] = static_cast<float>(domain[2 * axis + 1]);
        if (!std::isfinite(extent.lo[axis]) || !std::isfinite(extent.hi[axis]) ||
            domain[2 * axis] > domain[2 * axis + 1])
            throw std::invalid_argument("Domain requires three finite, ordered float32 intervals");
    }
}

struct Bounds { double values[3]; };

__device__ Bounds field_bounds(const Extent &data, int first, EbMode mode, double eps, int &error) {
    Bounds bounds{};
    double minimum = DBL_MAX;
    for (int axis = 0; axis < 3; ++axis) {
        bounds.values[axis] = double(data.hi[first + axis]) - data.lo[first + axis];
        minimum = fmin(minimum, bounds.values[axis]);
    }
    for (double &value : bounds.values) {
        value = mode == EbMode::Abs ? eps : eps * (mode == EbMode::RelMin ? minimum : value);
        if (!isfinite(value))
            error = 1;
    }
    return bounds;
}

__device__ inline float round_bound(double bound) {
    float result = static_cast<float>(min(bound, double(FLT_MAX)));
    if (double(result) > bound)
        result = nextafterf(result, 0.0f);
    return result;
}

__device__ inline float quantization_step(double bound, float lo, float hi) {
    if (bound == 0)
        return 0;
    const double magnitude = max(abs(double(lo)), abs(double(hi)));
    const double ulp = ldexp(1.0, ilogb(max(magnitude, 1e-30)) - 23);
    const double margin = max(0x1p-16, 2 * ulp / bound);
    if (margin >= 1.0)
        return 0;
    return static_cast<float>(
        min(2.0 * bound * (1.0 - margin), double(FLT_MAX)));
}

__device__ inline PositionParams make_position_params(const Extent &grid, Bounds bounds, int &error) {
    PositionParams params;
    for (int axis = 0; axis < 3; ++axis) {
        params.lo[axis] = grid.lo[axis];
        params.bound[axis] = round_bound(bounds.values[axis]);
        const float step = quantization_step(bounds.values[axis], grid.lo[axis], grid.hi[axis]);
        if (step == 0 || !isfinite(fmaf(0.5f, step, grid.lo[axis])))
            continue; // Encode on the anchor and save any off-bound values as exceptions.

        const double span = double(grid.hi[axis]) - grid.lo[axis];
        const double largest_cell = floor(span / step) + 1;
        if (largest_cell >= cell_limit) {
            error = 2;
            return params;
        }
        params.step[axis] = step;
        params.inv[axis] = static_cast<float>(1.0 / step);
        params.cmax[axis] = static_cast<uint32_t>(largest_cell);
    }
    const uint64_t last_key = morton(params.cmax[0], params.cmax[1], params.cmax[2]);
    params.bits = 64 - __clzll(last_key | 1);
    return params;
}

__device__ inline VelocityParams make_velocity_params(const Extent &data, Bounds bounds,
                                            int position_bits, int &error) {
    VelocityParams params;
    params.bits = 1;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = data.lo[axis + 3];
        const float hi = data.hi[axis + 3];
        params.bound[axis] = round_bound(bounds.values[axis]);
        float step = quantization_step(bounds.values[axis], lo, hi);
        if (lo == hi && (step == 0 || abs(double(lo) / step) >= INT16_MAX - 1))
            step = abs(lo); // Represent an exact constant as q = -1, 0, or 1.
        if (step == 0)
            continue;

        const double qlo = floorf(lo / step) - 1.0;
        const double qhi = ceilf(hi / step) + 1.0;
        if (qlo < INT16_MIN || qhi > INT16_MAX) {
            error = 3;
            return params;
        }
        params.step[axis] = step;
        params.inv[axis] = static_cast<float>(1.0 / step);
        params.offset[axis] = -static_cast<int32_t>(qlo);
        const uint32_t span = static_cast<uint32_t>(qhi - qlo);
        if (span)
            params.bits = max(int(params.bits), 32 - __clz(span));
    }
    const int full_bits = 3 * params.bits;
    params.key_bits = min(full_bits, 64 - position_bits);
    params.shift = full_bits - params.key_bits;
    return params;
}

struct Quantization {
    Extent grid;
    PositionParams position;
    VelocityParams velocity;
    int error{};
};

__global__ void plan_quantization(const uint32_t *range, Extent measured, Extent domain, bool fixed,
                                  EbMode mode, double pos, double vel, int channels, Quantization *result) {
    Quantization q{};
    if (range) {
        const int first = fixed && mode == EbMode::Abs ? 3 : 0;
        for (int axis = first; axis < channels; ++axis) {
            measured.lo[axis] = ordered_float(~range[2 * axis]);
            measured.hi[axis] = ordered_float(range[2 * axis + 1]);
            if (!isfinite(measured.lo[axis]) || !isfinite(measured.hi[axis])) {
                q.error = 4;
                *result = q;
                return;
            }
        }
    }
    // Only position axes are needed by the key kernels.
    const auto &grid = fixed ? domain : measured;
    for (int axis = 0; axis < 3; ++axis) {
        q.grid.lo[axis] = grid.lo[axis];
        q.grid.hi[axis] = grid.hi[axis];
    }
    const auto pb = field_bounds(measured, 0, mode, pos, q.error);
    if (!q.error)
        q.position = make_position_params(q.grid, pb, q.error);
    if (channels == 6 && !q.error) {
        const auto vb = field_bounds(measured, 3, mode, vel, q.error);
        if (!q.error)
            q.velocity = make_velocity_params(measured, vb, q.position.bits, q.error);
    }
    *result = q;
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
        key = morton32(cell[0], cell[1], cell[2]);
    else
        key = morton(cell[0], cell[1], cell[2]);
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

template<class Key, bool HasVelocity>
__global__ void quantize_kernel(Channels<const float> input, uint32_t n, Extent grid,
                                PositionParams position, VelocityParams velocity, Key *keys,
                                uint8_t *exception_masks, uint32_t *status) {
    // Verification reconstructs keys from file parameters, which omit reciprocals.
    if (!exception_masks) {
        for (int axis = 0; axis < 3; ++axis) {
            if (position.step[axis])
                position.inv[axis] = static_cast<float>(1.0 / position.step[axis]);
            if (HasVelocity && velocity.step[axis])
                velocity.inv[axis] = static_cast<float>(1.0 / velocity.step[axis]);
        }
    }
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const auto particle = quantize_particle<Key, HasVelocity>(input, i, grid, position, velocity);
        if (particle.invalid)
            atomicOr(status, invalid_input);
        if (particle.exceptions && exception_masks)
            atomicOr(status, needs_exceptions);
        if (exception_masks)
            exception_masks[i] = particle.exceptions;
        keys[i] = particle.key;
    }
}

template<class Key>
uint32_t make_keys(Channels<const float> input, uint32_t n, Extent grid, PositionParams position,
                   VelocityParams velocity, Key *keys, uint8_t *exception_masks) {
    DeviceBuffer<uint32_t> status(1);
    cuda_zero(status.get(), sizeof(uint32_t));
    if (velocity.bits)
        quantize_kernel<Key, true><<<grid_size(n), threads, 0, cuda_stream()>>>(input, n, grid, position, velocity,
                                                              keys, exception_masks, status.get());
    else
        quantize_kernel<Key, false><<<grid_size(n), threads, 0, cuda_stream()>>>(input, n, grid, position, velocity,
                                                               keys, exception_masks, status.get());
    cuda_check(cudaGetLastError());
    uint32_t result;
    status.download(&result, 1);
    if (result & invalid_input)
        throw std::invalid_argument("A particle value is nonfinite or a position is outside the domain");
    return result;
}

} // namespace hpz::detail
