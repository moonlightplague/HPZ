#pragma once

#include "codec_stream.cuh"
#include "velocity_quantization.cuh"

namespace hpz::detail {

template<class Key>
struct KeyStarts {
    const Key *keys;
    int velocity_bits;

    __device__ bool operator()(uint32_t i) const {
        return (keys[i] >> velocity_bits) != (keys[i - 1] >> velocity_bits);
    }
};

struct RunStarts {
    const uint32_t *flags;

    __device__ bool operator()(uint32_t i) const { return (flags[i / 32] >> (i & 31)) & 1u; }
};

template<class Starts>
__global__ void __launch_bounds__(superblock)
segment_counts(Starts starts, uint32_t n, uint32_t *counts) {
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    const int count = __syncthreads_count(i < n && (threadIdx.x == 0 || starts(i)));
    if (threadIdx.x == 0)
        counts[blockIdx.x] = count;
}

template<class Starts>
uint32_t segment_offsets(Starts starts, uint32_t n, const DeviceBuffer<uint32_t> &offsets) {
    const uint32_t blocks = superblocks(n);
    DeviceBuffer<uint32_t> counts(blocks);
    segment_counts<<<blocks, superblock>>>(starts, n, counts.get());
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemset(offsets.get(), 0, sizeof(uint32_t)));
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::InclusiveSum(temp, bytes, counts.get(), offsets.get() + 1, blocks);
    });
    uint32_t total;
    cuda_check(cudaMemcpy(&total, offsets.get() + blocks, sizeof(total), cudaMemcpyDeviceToHost));
    return total;
}

template<class T>
struct ArrayValues {
    const T *data;
    uint32_t count;

    __device__ T operator()(uint32_t i) const { return data[i]; }
};

template<class Key, class Gap>
__global__ void __launch_bounds__(superblock)
encode_segments(const Key *keys, uint32_t n, VelocityParams params, const uint32_t *starts,
                Axes<uint32_t> residuals, Gap *gaps) {
    using Scan = cub::BlockScan<int, superblock>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int32_t first_q[3][superblock];
    const uint32_t sb = blockIdx.x;
    const uint32_t i = sb * superblock + threadIdx.x;
    const bool valid = i < n;
    const KeyStarts<Key> key_starts{keys, params.key_bits};
    const bool first = valid && (threadIdx.x == 0 || key_starts(i));
    int rank;
    Scan(scan).InclusiveSum(int(first), rank);
    const uint32_t segment = rank - 1;
    if (first) {
        const uint64_t mask = (1ull << params.key_bits) - 1;
        const auto q = velocity_from_key(keys[i] & mask, params);
        for (int axis = 0; axis < 3; ++axis)
            first_q[axis][segment] = q.axes[axis];
    }
    __syncthreads();
    const uint32_t offset = starts[sb];
    if (first) {
        for (int axis = 0; axis < 3; ++axis) {
            const int32_t previous = segment ? first_q[axis][segment - 1] : 0;
            residuals.data[axis][offset + segment] = zigzag(first_q[axis][segment] - previous);
        }
    } else if (valid) {
        gaps[i - offset - rank] = keys[i] - keys[i - 1];
    }
}

template<class Key, class Gap>
void encode_multiset(Chunk &chunk, const Key *keys) {
    // Pack first-velocity residuals and gaps into global streams in segment order.
    const uint32_t blocks = superblocks(chunk.n);
    DeviceBuffer<uint32_t> starts(blocks + 1);
    chunk.segments = segment_offsets(KeyStarts<Key>{keys, chunk.velocity.key_bits}, chunk.n, starts);
    const uint32_t gap_count = chunk.n - chunk.segments;
    DeviceBuffer<uint32_t> residuals(size_t(chunk.segments) * 3);
    DeviceBuffer<Gap> gaps(gap_count);
    Axes<uint32_t> values;
    for (int axis = 0; axis < 3; ++axis)
        values.data[axis] = residuals.get() + size_t(axis) * chunk.segments;
    encode_segments<<<blocks, superblock>>>(keys, chunk.n, chunk.velocity, starts.get(), values, gaps.get());
    cuda_check(cudaGetLastError());
    for (int axis = 0; axis < 3; ++axis)
        chunk.residuals[axis] = encode_stream<uint32_t>(ArrayValues<uint32_t>{values.data[axis], chunk.segments});
    chunk.gaps = encode_stream<Gap>(ArrayValues<Gap>{gaps.get(), gap_count});
}

__global__ void gather_velocities(Axes<const float> input, uint32_t n, const uint32_t *ordered_rows,
                                  VelocityParams params, Axes<int16_t> q) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const uint32_t row = ordered_rows[i];
        for (int axis = 0; axis < 3; ++axis) {
            bool in_bound = true;
            q.data[axis][i] = quantize_velocity(input.data[axis][row], params, axis, in_bound);
        }
    }
}

struct LorenzoResiduals {
    const int16_t *q;
    uint32_t count;

    __device__ uint32_t operator()(uint32_t i) const {
        const int previous = i % superblock ? q[i - 1] : 0;
        return zigzag(q[i] - previous);
    }
};

inline void encode_lorenzo(Chunk &chunk, Axes<const float> input, const uint32_t *ordered_rows) {
    DeviceBuffer<int16_t> values(size_t(chunk.n) * 3);
    Axes<int16_t> q;
    for (int axis = 0; axis < 3; ++axis)
        q.data[axis] = values.get() + size_t(axis) * chunk.n;
    gather_velocities<<<grid_size(chunk.n), threads>>>(input, chunk.n, ordered_rows, chunk.velocity, q);
    cuda_check(cudaGetLastError());
    for (int axis = 0; axis < 3; ++axis)
        chunk.residuals[axis] = encode_stream<uint32_t>(LorenzoResiduals{q.data[axis], chunk.n});
}

constexpr uint32_t max_residual = 2 * (INT16_MAX - INT16_MIN);

__global__ void __launch_bounds__(superblock)
decode_lorenzo_axis(StreamView stream, uint32_t n, VelocityParams params, int axis, float *output,
                    uint32_t *error) {
    using Scan = cub::BlockScan<int, superblock>;
    __shared__ GolombShared shared;
    __shared__ typename Scan::TempStorage scan;
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    uint32_t residual;
    if (!decode_block(stream, shared, residual) || __syncthreads_or(residual > max_residual)) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }

    int q;
    Scan(scan).InclusiveSum(unzigzag(residual), q);
    if (i < n) {
        const float value = reconstruct_velocity(q, params.step[axis]);
        if (q < INT16_MIN || q > INT16_MAX || q + params.offset[axis] < 0 ||
            q + params.offset[axis] >= (1 << params.bits) ||
            (params.step[axis] == 0 && q != 0) || !isfinite(value)) {
            atomicExch(error, 1u);
        } else {
            output[i] = value;
        }
    }
}

inline void decode_lorenzo(const Chunk &chunk, Axes<float> output, uint32_t *error) {
    for (int axis = 0; axis < 3; ++axis) {
        const UploadedStream stream(chunk.residuals[axis]);
        decode_lorenzo_axis<<<superblocks(chunk.n), superblock>>>(stream.view(), chunk.n, chunk.velocity,
                                                                  axis, output.data[axis], error);
        cuda_check(cudaGetLastError());
    }
}

template<class Gap>
__global__ void __launch_bounds__(superblock)
decode_segments(RunStarts starts, uint32_t n, VelocityParams params, const uint32_t *offsets,
                Axes<const uint32_t> residuals, const Gap *gaps, Axes<float> output, uint32_t *error) {
    using IntScan = cub::BlockScan<int, superblock>;
    using WideScan = cub::BlockScan<unsigned long long, superblock>;
    __shared__ typename IntScan::TempStorage int_scan;
    __shared__ typename WideScan::TempStorage wide_scan;
    __shared__ uint64_t first_keys[superblock], gap_bases[superblock];

    const uint32_t sb = blockIdx.x;
    const uint32_t i = sb * superblock + threadIdx.x;
    const bool valid = i < n;
    const bool first = valid && (threadIdx.x == 0 || starts(i));
    int rank, segments;
    IntScan(int_scan).InclusiveSum(int(first), rank, segments);
    __syncthreads();
    const uint32_t offset = offsets[sb];
    const bool load_first = threadIdx.x < segments;
    QuantizedVelocity q;
    for (int axis = 0; axis < 3; ++axis) {
        const uint32_t delta = load_first ? residuals.data[axis][offset + threadIdx.x] : 0;
        if (__syncthreads_or(delta > max_residual)) {
            if (threadIdx.x == 0)
                atomicExch(error, 1u);
            return;
        }
        IntScan(int_scan).InclusiveSum(unzigzag(delta), q.axes[axis]);
        __syncthreads();
    }
    if (__syncthreads_or(load_first && !valid_velocity(q, params))) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }
    if (load_first)
        first_keys[threadIdx.x] = velocity_key(q, params);

    const uint64_t mask = (1ull << params.key_bits) - 1;
    const uint64_t gap = valid && !first ? gaps[i - offset - rank] : 0;
    if (__syncthreads_or(gap > mask)) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }
    unsigned long long cumulative;
    WideScan(wide_scan).InclusiveSum(gap, cumulative);
    if (first)
        gap_bases[rank - 1] = cumulative;
    __syncthreads();

    if (valid) {
        const uint64_t key = first_keys[rank - 1] + (cumulative - gap_bases[rank - 1]);
        const auto result = velocity_from_key(key, params);
        if (key > mask || !valid_velocity(result, params)) {
            atomicExch(error, 1u);
        } else {
            for (int axis = 0; axis < 3; ++axis)
                output.data[axis][i] = reconstruct_velocity(result.axes[axis], params.step[axis]);
        }
    }
}

template<class Gap>
void decode_multiset(const Chunk &chunk, RunStarts starts, Axes<float> output,
                     const DeviceBuffer<uint32_t> &error) {
    const uint32_t blocks = superblocks(chunk.n);
    DeviceBuffer<uint32_t> offsets(blocks + 1);
    if (segment_offsets(starts, chunk.n, offsets) != chunk.segments)
        throw std::runtime_error("Invalid HPZ file: velocity segment count");

    DeviceBuffer<uint32_t> residuals(size_t(chunk.segments) * 3);
    Axes<const uint32_t> values;
    for (int axis = 0; axis < 3; ++axis) {
        uint32_t *axis_values = residuals.get() + size_t(axis) * chunk.segments;
        decode_array(chunk.residuals[axis], chunk.segments, axis_values, error.get());
        values.data[axis] = axis_values;
    }
    const uint32_t gap_count = chunk.n - chunk.segments;
    DeviceBuffer<Gap> gaps(gap_count);
    decode_array(chunk.gaps, gap_count, gaps.get(), error.get());
    check_decode_error(error, "Invalid HPZ file: malformed velocity stream");

    decode_segments<<<blocks, superblock>>>(starts, chunk.n, chunk.velocity, offsets.get(),
                                             values, gaps.get(), output, error.get());
    cuda_check(cudaGetLastError());
}

} // namespace hpz::detail
