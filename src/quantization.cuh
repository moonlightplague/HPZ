#pragma once

#include "cuda_util.cuh"
#include "velocity_quantization.cuh"

#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <thread>
#include <vector>

namespace hpz::detail {

struct Extent {
    float lo[6]{}, hi[6]{};
};

class InputChunk {
public:
    InputChunk(const Fields &fields, uint64_t offset, size_t count, int channels) {
        const float *input[] = {fields.x, fields.y, fields.z, fields.vx, fields.vy, fields.vz};
        if (fields.on_device) {
            for (int axis = 0; axis < channels; ++axis)
                fields_.data[axis] = input[axis] + offset;
            return;
        }

        const size_t bytes = size_t(count) * sizeof(float);
        auto *device = static_cast<float *>(execution_stream->input_buffer(bytes * channels));
        for (int axis = 0; axis < channels; ++axis) {
            fields_.data[axis] = device + size_t(count) * axis;
            cuda_check(cudaMemcpyAsync(device + size_t(count) * axis, input[axis] + offset, bytes,
                                       cudaMemcpyHostToDevice, cuda_stream()));
        }
    }

    Channels<const float> view() const { return fields_; }

private:
    Channels<const float> fields_;
};

__host__ __device__ inline uint32_t ordered_bits(float value) {
#ifdef __CUDA_ARCH__
    const uint32_t bits = __float_as_uint(value);
#else
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
#endif
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

inline float ordered_float(uint32_t ordered) {
    const uint32_t bits = ordered & 0x80000000u ? ordered & 0x7fffffffu : ~ordered;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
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
            atomicMin(range + 2 * axis, reduced.lo);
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

inline Extent device_extent(const Fields &fields, uint32_t chunk_size, int first, int channels) {
    Extent extent;
    if (first == channels)
        return extent;
    uint32_t range[12] = {UINT32_MAX, 0, UINT32_MAX, 0, UINT32_MAX, 0,
                          UINT32_MAX, 0, UINT32_MAX, 0, UINT32_MAX, 0};
    DeviceBuffer<uint32_t> device_range(12);
    device_range.upload(range, 12);
    for (uint64_t offset = 0; offset < fields.n; offset += chunk_size) {
        const uint32_t n = std::min<uint64_t>(fields.n - offset, chunk_size);
        const InputChunk input(fields, offset, n, channels);
        if (first == 3)
            launch_range<3, 6>(input.view(), n, device_range.get());
        else if (channels == 3)
            launch_range<0, 3>(input.view(), n, device_range.get());
        else
            launch_range<0, 6>(input.view(), n, device_range.get());
    }
    device_range.download(range, 12);
    for (int axis = first; axis < channels; ++axis) {
        extent.lo[axis] = ordered_float(range[2 * axis]);
        extent.hi[axis] = ordered_float(range[2 * axis + 1]);
        if (!std::isfinite(extent.lo[axis]) || !std::isfinite(extent.hi[axis]))
            throw std::invalid_argument("Particle fields must contain finite values");
    }
    return extent;
}

// Scan host fields before streaming chunks to the GPU.
// Ordered integers reproduce the device extrema for signed zeros and put nonfinite values at the ends.
inline Extent host_extent(const Fields &fields, int first_axis, int channels) {
    const float *axes[]{fields.x, fields.y, fields.z, fields.vx, fields.vy, fields.vz};
    const unsigned limit = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    const unsigned workers = std::min<uint64_t>(limit, 1 + fields.n / min_chunk);
    using Ranges = std::array<OrderedRange, 6>;
    auto scan = [&](unsigned worker) {
        const size_t first = fields.n * worker / workers;
        const size_t last = fields.n * (worker + 1) / workers;
        Ranges ranges{};
        for (int a = first_axis; a < channels; ++a) {
            uint32_t lo = UINT32_MAX, hi = 0;
            for (size_t i = first; i < last; ++i) {
                const uint32_t bits = ordered_bits(axes[a][i]);
                lo = std::min(lo, bits);
                hi = std::max(hi, bits);
            }
            ranges[a] = {lo, hi};
        }
        return ranges;
    };
    std::vector<std::future<Ranges>> pending;
    for (unsigned i = 1; i < workers; ++i)
        pending.push_back(std::async(std::launch::async, scan, i));
    Ranges ranges = scan(0);
    for (auto &task : pending) {
        const auto part = task.get();
        for (int a = first_axis; a < channels; ++a) {
            ranges[a].lo = std::min(ranges[a].lo, part[a].lo);
            ranges[a].hi = std::max(ranges[a].hi, part[a].hi);
        }
    }
    Extent extent;
    for (int a = first_axis; a < channels; ++a) {
        extent.lo[a] = ordered_float(ranges[a].lo);
        extent.hi[a] = ordered_float(ranges[a].hi);
        if (!std::isfinite(extent.lo[a]) || !std::isfinite(extent.hi[a]))
            throw std::invalid_argument("Particle fields must contain finite values");
    }
    return extent;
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

inline std::array<double, 3> field_bounds(const Extent &data, int first, EbMode mode, double eps) {
    std::array<double, 3> ranges;
    for (int axis = 0; axis < 3; ++axis)
        ranges[axis] = double(data.hi[first + axis]) - data.lo[first + axis];
    const double minimum = *std::min_element(ranges.begin(), ranges.end());
    std::array<double, 3> bounds;
    for (int axis = 0; axis < 3; ++axis) {
        bounds[axis] = mode == EbMode::Abs ? eps : eps * (mode == EbMode::RelMin ? minimum : ranges[axis]);
        if (!std::isfinite(bounds[axis]))
            throw std::invalid_argument("Particle error bound overflow");
    }
    return bounds;
}

inline float round_bound(double bound) {
    float result = static_cast<float>(std::min(bound, double(std::numeric_limits<float>::max())));
    if (double(result) > bound)
        result = std::nextafter(result, 0.0f);
    return result;
}

inline float quantization_step(double bound, float lo, float hi) {
    if (bound == 0)
        return 0;
    const double magnitude = std::max(std::abs(double(lo)), std::abs(double(hi)));
    const double ulp = std::ldexp(1.0, std::ilogb(std::max(magnitude, 1e-30)) - 23);
    const double margin = std::max(0x1p-16, 2 * ulp / bound);
    if (margin >= 1.0)
        return 0;
    return static_cast<float>(
        std::min(2.0 * bound * (1.0 - margin), double(std::numeric_limits<float>::max())));
}

inline PositionParams make_position_params(const Extent &grid, const std::array<double, 3> &bounds) {
    PositionParams params;
    for (int axis = 0; axis < 3; ++axis) {
        params.lo[axis] = grid.lo[axis];
        params.bound[axis] = round_bound(bounds[axis]);
        const float step = quantization_step(bounds[axis], grid.lo[axis], grid.hi[axis]);
        if (step == 0 || !std::isfinite(std::fma(0.5f, step, grid.lo[axis])))
            continue; // Encode on the anchor and save any off-bound values as exceptions.

        const double span = double(grid.hi[axis]) - grid.lo[axis];
        const double largest_cell = std::floor(span / step) + 1;
        if (largest_cell >= cell_limit)
            throw std::invalid_argument("Position grid exceeds 21 bits per axis");
        params.step[axis] = step;
        params.inv[axis] = static_cast<float>(1.0 / step);
        params.cmax[axis] = static_cast<uint32_t>(largest_cell);
    }
    const uint64_t last_key = morton(params.cmax[0], params.cmax[1], params.cmax[2]);
    params.bits = 64 - __builtin_clzll(last_key | 1);
    return params;
}

inline VelocityParams make_velocity_params(const Extent &data, const std::array<double, 3> &bounds,
                                            int position_bits) {
    VelocityParams params;
    params.bits = 1;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = data.lo[axis + 3];
        const float hi = data.hi[axis + 3];
        params.bound[axis] = round_bound(bounds[axis]);
        float step = quantization_step(bounds[axis], lo, hi);
        if (lo == hi && (step == 0 || std::abs(double(lo) / step) >= INT16_MAX - 1))
            step = std::abs(lo); // Represent an exact constant as q = -1, 0, or 1.
        if (step == 0)
            continue;

        const double qlo = std::floor(lo / step) - 1.0;
        const double qhi = std::ceil(hi / step) + 1.0;
        if (qlo < INT16_MIN || qhi > INT16_MAX)
            throw std::invalid_argument("Velocity grid exceeds signed 16-bit quantized values");
        params.step[axis] = step;
        params.inv[axis] = static_cast<float>(1.0 / step);
        params.offset[axis] = -static_cast<int32_t>(qlo);
        const uint32_t span = static_cast<uint32_t>(qhi - qlo);
        if (span)
            params.bits = std::max<int>(params.bits, 32 - __builtin_clz(span));
    }
    const int full_bits = 3 * params.bits;
    params.key_bits = std::min(full_bits, 64 - position_bits);
    params.shift = full_bits - params.key_bits;
    return params;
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
