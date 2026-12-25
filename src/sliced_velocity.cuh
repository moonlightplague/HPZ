#pragma once

#include "velocity.cuh"
#include "encode_options.hpp"
#include "token_entropy.cuh"

namespace hpz::detail {

struct SliceCounts {
    uint32_t segments, first_codes, gap_codes;
};

struct SliceLayout {
    SliceCounts counts;
    uint32_t words[4];
};

__host__ __device__ inline uint32_t code_count(uint32_t values) {
    return (values + warp_size - 1) / warp_size;
}

__host__ __device__ inline SliceCounts slice_counts(uint32_t valid, uint32_t segments) {
    return {segments, code_count(segments), code_count(valid - segments)};
}

struct AddSliceCounts {
    __host__ __device__ SliceCounts operator()(SliceCounts a, SliceCounts b) const {
        return {a.segments + b.segments, a.first_codes + b.first_codes, a.gap_codes + b.gap_codes};
    }
};

struct AddSliceLayout {
    __host__ __device__ SliceLayout operator()(const SliceLayout &a, const SliceLayout &b) const {
        SliceLayout result{AddSliceCounts{}(a.counts, b.counts), {}};
        for (int j = 0; j < 4; ++j)
            result.words[j] = a.words[j] + b.words[j];
        return result;
    }
};

template<class T, class Sum>
T scan_slices(const T *slices, const DeviceBuffer<T> &offsets,
              uint32_t blocks, Sum sum) {
    cuda_zero(offsets.get(), sizeof(T));
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::InclusiveScan(temp, bytes, slices, offsets.get() + 1, sum, blocks, cuda_stream());
    });
    T total;
    cuda_transfer(&total, offsets.get() + blocks, sizeof(T), cudaMemcpyDeviceToHost);
    return total;
}

constexpr int slice_threads = 256;
constexpr int slice_items = superblock / slice_threads;
using SegmentScan = cub::BlockScan<int, slice_threads>;

template<class Gap>
struct VelocitySymbols {
    uint32_t first[3][superblock];
    Gap gaps[superblock];
    SegmentScan::TempStorage scan;
};

template<class Key, class Gap>
__device__ uint32_t make_velocity_symbols(const Key *keys, uint32_t valid, VelocityParams params,
                                          VelocitySymbols<Gap> &symbols) {
    const uint32_t begin = threadIdx.x * slice_items;
    const KeyStarts<Key> starts{keys, params.key_bits};
    int first[slice_items], rank[slice_items], segments;
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = begin + j;
        first[j] = i < valid && (i == 0 || starts(i));
    }
    SegmentScan(symbols.scan).InclusiveSum(first, rank, segments);
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = begin + j;
        if (first[j]) {
            const uint64_t mask = (1ull << params.key_bits) - 1;
            const auto q = velocity_from_key(keys[i] & mask, params);
            for (int axis = 0; axis < 3; ++axis)
                symbols.first[axis][rank[j] - 1] = static_cast<uint32_t>(q.axes[axis] + 32768);
        } else if (i < valid) {
            symbols.gaps[i - rank[j]] = keys[i] - keys[i - 1];
        }
    }
    __syncthreads();

    uint32_t residuals[3][slice_items]{};
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = begin + j;
        if (i < segments) {
            for (int axis = 0; axis < 3; ++axis) {
                const int value = static_cast<int>(symbols.first[axis][i]);
                const int previous = i ? static_cast<int>(symbols.first[axis][i - 1]) : 32768;
                residuals[axis][j] = zigzag(value - previous);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        if (begin + j < segments) {
            for (int axis = 0; axis < 3; ++axis)
                symbols.first[axis][begin + j] = residuals[axis][j];
        }
    }
    __syncthreads();
    return segments;
}

constexpr uint32_t velocity_plan_codes = 4 * codes_per_superblock;

struct VelocityPlans {
    uint8_t *codes = nullptr;
    SliceLayout *layouts = nullptr;
};

template<class Gap>
struct VelocityPlanScratch {
    VelocitySymbols<Gap> symbols;
    uint32_t bits[4][codes_per_superblock];
};

template<class Key, class Gap>
__device__ void plan_velocity_slice(const Key *keys, uint32_t valid, VelocityParams params,
                                     uint8_t *block_codes, SliceLayout &slice, VelocityPlanScratch<Gap> &scratch) {
    const uint32_t segments = make_velocity_symbols(keys, valid, params, scratch.symbols);
    const SliceCounts counts = slice_counts(valid, segments);
    if (threadIdx.x == 0)
        slice.counts = counts;

    const uint32_t warp = threadIdx.x / warp_size;
    const uint32_t lane = threadIdx.x % warp_size;
    const uint32_t first_work = 3 * counts.first_codes;
    for (uint32_t work = warp; work < first_work + counts.gap_codes; work += slice_threads / warp_size) {
        const bool gap = work >= first_work;
        const uint32_t axis = gap ? 3 : work / counts.first_codes;
        const uint32_t group = gap ? work - first_work : work - axis * counts.first_codes;
        const uint32_t begin = group * warp_size;
        const uint32_t count = min(uint32_t(warp_size), (gap ? valid - segments : segments) - begin);
        WarpCode choice;
        if (gap) {
            const Gap value = lane < count ? scratch.symbols.gaps[begin + lane] : 0;
            choice = choose_code<Gap>(value, count, lane < count);
        } else {
            const uint32_t value = lane < count ? scratch.symbols.first[axis][begin + lane] : 0;
            choice = choose_code<uint32_t>(value, count, lane < count);
        }
        if (lane == 0) {
            block_codes[axis * codes_per_superblock + group] = choice.code;
            scratch.bits[axis][group] = choice.bits;
        }
    }
    __syncthreads();
    if (warp < 4) {
        const uint32_t count = warp == 3 ? counts.gap_codes : counts.first_codes;
        const uint32_t sum = warp_sum(lane < count ? scratch.bits[warp][lane] : 0);
        if (lane == 0)
            slice.words[warp] = (sum + 31) / 32;
    }
    __syncthreads();
}

template<class Key, class Gap>
__global__ void __launch_bounds__(slice_threads, 3)
plan_velocity_slices(const Key *keys, uint32_t n, VelocityParams params, VelocityPlans plan) {
    __shared__ VelocityPlanScratch<Gap> scratch;
    const uint32_t start = blockIdx.x * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - start);
    plan_velocity_slice(keys + start, valid, params, plan.codes + blockIdx.x * velocity_plan_codes,
                        plan.layouts[blockIdx.x], scratch);
}

struct SlicedStreams {
    uint8_t *codes[4];
    uint32_t *words[4];
    uint16_t *sizes;
};

template<class T>
__device__ void write_velocity_slice(const T *input, uint32_t values, const uint8_t *codes,
                                     uint8_t *out_codes, uint32_t code_offset,
                                     uint32_t *out_words, uint32_t word_offset, uint32_t size,
                                     uint32_t *words, WriteScan<slice_items>::TempStorage &scan) {
    if (threadIdx.x < code_count(values))
        out_codes[code_offset + threadIdx.x] = codes[threadIdx.x];
    if (size) {
        T symbols[slice_items]{};
        int selectors[slice_items];
        const uint32_t begin = threadIdx.x * slice_items;
        const uint32_t warp = begin / warp_size;
        const int code = begin < values ? codes[warp] : raw_code;
#pragma unroll
        for (int j = 0; j < slice_items; ++j) {
            const bool valid = begin + j < values;
            symbols[j] = valid ? input[begin + j] : 0;
            selectors[j] = valid ? code : raw_code;
        }
        write_items(symbols, selectors, size, out_words + word_offset, words, scan);
    }
}

template<class Key, class Gap>
__global__ void __launch_bounds__(slice_threads, 3)
write_velocity_slices(const Key *keys, uint32_t n, VelocityParams params, const uint8_t *codes,
                      const SliceLayout *offsets, SlicedStreams output, bool token_gaps) {
    __shared__ VelocitySymbols<Gap> symbols;
    __shared__ uint32_t words[superblock * sizeof(Gap) / sizeof(uint32_t)];
    __shared__ WriteScan<slice_items>::TempStorage scan;
    const uint32_t sb = blockIdx.x;
    const uint32_t start = sb * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - start);
    const uint32_t segments = make_velocity_symbols(keys + start, valid, params, symbols);
    const SliceLayout begin = offsets[sb];
    const SliceLayout end = offsets[sb + 1];
    // Emit the four v1 size tables in stream order while the prefix
    // differences are already available. Each slice has at most 2048 words.
    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            output.sizes[j * gridDim.x + sb] = static_cast<uint16_t>(end.words[j] - begin.words[j]);
    }
    const uint8_t *block_codes = codes + sb * 4 * codes_per_superblock;
    for (int axis = 0; axis < 3; ++axis) {
        write_velocity_slice(symbols.first[axis], segments, block_codes + axis * codes_per_superblock,
                             output.codes[axis], begin.counts.first_codes, output.words[axis],
                             begin.words[axis], end.words[axis] - begin.words[axis], words, scan);
    }
    if (!token_gaps)
        write_velocity_slice(symbols.gaps, valid - segments, block_codes + 3 * codes_per_superblock,
                             output.codes[3], begin.counts.gap_codes, output.words[3],
                             begin.words[3], end.words[3] - begin.words[3], words, scan);
}

template<class Key, class Gap>
void try_token_gaps(Chunk &chunk, const Key *keys, uint64_t budget = UINT64_MAX,
                    const SliceLayout *offsets = nullptr);

// With preflight, Token gaps are tried against the planned Golomb size first,
// and the Golomb Gap stream is written only when Token does not replace it.
template<class Key, class Gap>
void encode_velocity_slices(Chunk &chunk, const Key *keys, VelocityPlans plan = {}, bool preflight = false) {
    const uint32_t blocks = superblocks(chunk.n);
    DeviceBuffer<SliceLayout> layout(plan.layouts ? 0 : blocks), offsets(blocks + 1);
    DeviceBuffer<uint8_t> plan_codes(plan.layouts ? 0 : size_t(blocks) * velocity_plan_codes);
    if (!plan.layouts) {
        plan = {plan_codes.get(), layout.get()};
        plan_velocity_slices<Key, Gap><<<blocks, slice_threads, 0, cuda_stream()>>>(
            keys, chunk.n, chunk.velocity, plan);
        cuda_check(cudaGetLastError());
    }
    const SliceLayout total = scan_slices(plan.layouts, offsets, blocks, AddSliceLayout{});
    chunk.segments = total.counts.segments;
    chunk.sliced_velocities = true;
    if (preflight)
        try_token_gaps<Key, Gap>(chunk, keys, uint64_t(total.counts.gap_codes) + 4 * total.words[3], offsets.get());
    const bool token_gaps = chunk.gaps.token;

    const uint32_t code_count[] = {total.counts.first_codes, total.counts.first_codes,
                                  total.counts.first_codes, total.counts.gap_codes};
    DeviceBuffer<uint8_t> codes0(code_count[0]), codes1(code_count[1]), codes2(code_count[2]),
                          codes3(token_gaps ? 0 : code_count[3]);
    Stream *streams[] = {&chunk.residuals[0], &chunk.residuals[1], &chunk.residuals[2], &chunk.gaps};
    const DeviceBuffer<uint8_t> *codes[] = {&codes0, &codes1, &codes2, &codes3};
    DeviceBuffer<uint16_t> sizes(4 * blocks);
    SlicedStreams view{};
    view.sizes = sizes.get();
    for (int j = 0; j < 4; ++j) {
        if (j == 3 && token_gaps)
            continue;
        view.codes[j] = codes[j]->get();
        view.words[j] = streams[j]->allocate_words(total.words[j]);
    }
    write_velocity_slices<Key, Gap><<<blocks, slice_threads, 0, cuda_stream()>>>(keys, chunk.n, chunk.velocity,
                                                            plan.codes, offsets.get(), view, token_gaps);
    cuda_check(cudaGetLastError());

    DownloadBatch downloads(batch_encode_downloads());
    for (int j = 0; j < 4; ++j) {
        Stream &stream = *streams[j];
        if (j == 3 && token_gaps)
            continue;
        stream.codes.resize(code_count[j]);
        stream.sizes.resize(blocks);
        downloads.copy(stream.codes.data(), codes[j]->get(), code_count[j]);
        downloads.copy(stream.sizes.data(), sizes.get() + j * blocks, blocks);
    }
    downloads.finish();
}

__device__ inline uint32_t segment_bits(RunStarts starts, uint32_t block, uint32_t word, uint32_t valid) {
    const uint32_t begin = word * warp_size;
    if (begin >= valid)
        return 0;
    uint32_t bits = starts.flags[block * codes_per_superblock + word] | (word == 0 ? 1u : 0u);
    const uint32_t size = valid - begin;
    if (size < warp_size)
        bits &= (1u << size) - 1;
    return bits;
}

__global__ void count_velocity_slices(RunStarts starts, uint32_t n, SliceCounts *counts) {
    const uint32_t sb = (blockIdx.x * blockDim.x + threadIdx.x) / warp_size;
    if (sb < (n + superblock - 1) / superblock) {
        const uint32_t lane = threadIdx.x % warp_size;
        const uint32_t valid = min(uint32_t(superblock), n - sb * superblock);
        const uint32_t segments = warp_sum(uint32_t(__popc(segment_bits(starts, sb, lane, valid))));
        if (lane == 0)
            counts[sb] = slice_counts(valid, segments);
    }
}

template<class Gap>
struct GapValues {
    const Gap *values;

    __device__ Gap operator()(uint32_t i) const { return values[i]; }
};

struct PackedGapSlice {
    const SliceLayout *offsets;

    __device__ uint32_t operator()(uint32_t slice) const {
        return slice * superblock - offsets[slice].counts.segments;
    }
};

// Fused also counts the Token histogram in shared memory, which replaces token_histogram.
template<class Starts, class Key, class Gap, bool Fused = false, class SliceStart = FixedTokenSlice>
__global__ void prepare_gap_tokens(Starts starts, const Key *keys, uint32_t n,
                                   Gap *gaps, uint8_t *contexts, uint16_t *sizes, uint32_t *histogram = nullptr,
                                   SliceStart gap_start = {}) {
    __shared__ SegmentScan::TempStorage scratch;
    __shared__ uint16_t heads[superblock + 1];
    constexpr int bins = gap_token_contexts * token_symbols;
    __shared__ uint32_t local_histogram[Fused ? bins : 1];
    if constexpr (Fused) {
        for (int bin = threadIdx.x; bin < bins; bin += blockDim.x)
            local_histogram[bin] = 0;
    }
    const uint32_t slice = blockIdx.x;
    const uint32_t base = slice * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - base);
    const uint32_t begin = threadIdx.x * slice_items;
    int first[slice_items], rank[slice_items], segments;
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = begin + j;
        first[j] = i < valid && (i == 0 || starts(base + i));
    }
    SegmentScan(scratch).InclusiveSum(first, rank, segments);
    if (threadIdx.x == 0) {
        heads[segments] = valid;
        sizes[slice] = valid - segments;
    }
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        if (first[j])
            heads[rank[j] - 1] = begin + j;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = begin + j;
        if (i < valid && !first[j]) {
            const uint32_t offset = gap_start(slice) + i - rank[j];
            const uint32_t length = heads[rank[j]] - heads[rank[j] - 1];
            const uint32_t context = min(bit_length(length), gap_token_contexts + 1) - 2;
            contexts[offset] = context;
            if (keys) {
                const Gap gap = keys[base + i] - keys[base + i - 1];
                gaps[offset] = gap;
                if constexpr (Fused)
                    atomicAdd(local_histogram + context * token_symbols + split_token(gap).symbol, 1u);
            }
        }
    }
    if constexpr (Fused) {
        __syncthreads();
        for (int bin = threadIdx.x; bin < bins; bin += blockDim.x)
            if (local_histogram[bin])
                atomicAdd(histogram + bin, local_histogram[bin]);
    }
}

template<class Key, class Gap, class SliceStart>
void encode_token_gaps(Chunk &chunk, const Key *keys, uint64_t budget, uint32_t capacity, SliceStart gap_start) {
    const uint32_t blocks = superblocks(chunk.n);
    DeviceBuffer<Gap> values(capacity);
    DeviceBuffer<uint8_t> contexts(capacity);
    DeviceBuffer<uint16_t> sizes(blocks);
    constexpr int bins = gap_token_contexts * token_symbols;
    DeviceBuffer<uint32_t> histogram(bins);
    cuda_zero(histogram.get(), bins * sizeof(uint32_t));
    prepare_gap_tokens<KeyStarts<Key>, Key, Gap, true, SliceStart><<<blocks, slice_threads, 0, cuda_stream()>>>(
        KeyStarts<Key>{keys, chunk.velocity.key_bits}, keys, chunk.n, values.get(), contexts.get(), sizes.get(),
        histogram.get(), gap_start);
    cuda_check(cudaGetLastError());
    try_token_stream<gap_token_contexts>(
        chunk.gaps, TokenInput<GapValues<Gap>, SliceStart>{{values.get()}, chunk.n, sizes.get(), contexts.get(),
                                                          gap_start}, budget, &histogram);
}

template<class Key, class Gap>
void try_token_gaps(Chunk &chunk, const Key *keys, uint64_t budget, const SliceLayout *offsets) {
    if (chunk.n == chunk.segments)
        return;
    if (offsets && compact_token_gaps()) {
        encode_token_gaps<Key, Gap>(chunk, keys, budget, chunk.n - chunk.segments, PackedGapSlice{offsets});
    } else {
        encode_token_gaps<Key, Gap>(chunk, keys, budget, chunk.n, FixedTokenSlice{});
    }
}

struct VelocityStreamViews {
    StreamView residual[3];
    StreamView gaps;
};

struct AddQuantizedVelocity {
    __device__ QuantizedVelocity operator()(QuantizedVelocity left, QuantizedVelocity right) const {
        return {{left.axes[0] + right.axes[0], left.axes[1] + right.axes[1], left.axes[2] + right.axes[2]}};
    }
};

template<class Gap>
__global__ void __launch_bounds__(slice_threads, 3)
decode_velocity_slices(VelocityStreamViews streams, RunStarts starts, uint32_t n,
                       VelocityParams params, const SliceCounts *offsets, Axes<float> output,
                       uint32_t *error, const Gap *token_gaps) {
    using ResidualScan = cub::BlockScan<QuantizedVelocity, slice_threads>;
    using WideScan = cub::BlockScan<unsigned long long, slice_threads>;
    __shared__ GolombDecode<slice_threads> golomb;
    __shared__ typename ResidualScan::TempStorage residual_scan;
    __shared__ typename WideScan::TempStorage gap_scan;
    __shared__ uint32_t flags[codes_per_superblock], first_rank[codes_per_superblock];
    __shared__ uint64_t first_keys[superblock], gap_bases[superblock];
    __shared__ Gap gaps[superblock];

    const uint32_t sb = blockIdx.x;
    const uint32_t base = sb * superblock;
    const uint32_t begin = threadIdx.x * slice_items;
    const uint32_t valid = min(uint32_t(superblock), n - base);
    const uint32_t segments = offsets[sb + 1].segments - offsets[sb].segments;
    const uint32_t gap_count = valid - segments;
    if (threadIdx.x < warp_size) {
        const uint32_t lane = threadIdx.x;
        const uint32_t bits = segment_bits(starts, sb, lane, valid);
        const uint32_t local = __popc(bits);
        uint32_t inclusive = local;
#pragma unroll
        for (int offset = 1; offset < warp_size; offset <<= 1) {
            const uint32_t before = __shfl_up_sync(full_warp, inclusive, offset);
            if (lane >= offset)
                inclusive += before;
        }
        flags[lane] = bits;
        first_rank[lane] = inclusive - local;
    }
    __syncthreads();
    const uint32_t word = begin / warp_size;
    const uint32_t bits = flags[word];
    uint32_t first[slice_items], rank[slice_items];
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t bit = 1u << ((begin + j) % warp_size);
        first[j] = (bits & bit) != 0;
        rank[j] = first_rank[word] + __popc(bits & (bit - 1)) + first[j];
    }

    QuantizedVelocity q[slice_items];
    bool invalid = false;
    for (int axis = 0; axis < 3; ++axis) {
        uint32_t delta[slice_items];
        if (!decode_items(streams.residual[axis], offsets[sb].first_codes, segments, golomb, delta)) {
            if (threadIdx.x == 0)
                atomicExch(error, 1u);
            return;
        }
#pragma unroll
        for (int j = 0; j < slice_items; ++j) {
            invalid |= delta[j] > max_residual;
            q[j].axes[axis] = delta[j] <= max_residual ? unzigzag(delta[j]) : 0;
        }
    }
    ResidualScan(residual_scan).InclusiveScan(q, q, AddQuantizedVelocity{});
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = begin + j;
        if (i < segments) {
            if (!valid_velocity(q[j], params))
                invalid = true;
            else
                first_keys[i] = velocity_key(q[j], params);
        }
    }
    if (__syncthreads_or(invalid)) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }

    const uint64_t mask = (1ull << params.key_bits) - 1;
    Gap gap[slice_items];
    if (token_gaps) {
#pragma unroll
        for (int j = 0; j < slice_items; ++j)
            gap[j] = begin + j < gap_count ? token_gaps[base + begin + j] : 0;
    } else if (!decode_items(streams.gaps, offsets[sb].gap_codes, gap_count, golomb, gap)) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        invalid |= gap[j] > mask;
        if (begin + j < gap_count)
            gaps[begin + j] = gap[j];
    }
    if (__syncthreads_or(invalid)) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }

    unsigned long long local_gap[slice_items], cumulative[slice_items];
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = begin + j;
        local_gap[j] = i < valid && !first[j] ? gaps[i - rank[j]] : 0;
    }
    WideScan(gap_scan).InclusiveSum(local_gap, cumulative);
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        if (first[j])
            gap_bases[rank[j] - 1] = cumulative[j];
    }
    __syncthreads();

    float values[3][slice_items]{};
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        if (begin + j < valid) {
            const int segment = rank[j] - 1;
            const uint64_t key = first_keys[segment] + (cumulative[j] - gap_bases[segment]);
            const auto velocity = velocity_from_key(key, params);
            invalid |= key > mask;
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                const int value = velocity.axes[axis];
                const float step = params.step[axis];
                const float decoded = reconstruct_velocity(value, step);
                invalid |= value < INT16_MIN || value > INT16_MAX || (step == 0 && value != 0) || !isfinite(decoded);
                values[axis][j] = decoded;
            }
        }
    }
    if (invalid) {
        atomicExch(error, 1u);
        return;
    }
    if (begin >= valid)
        return;

#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        float *dest = output.data[axis] + base + begin;
        if (begin + slice_items <= valid && reinterpret_cast<uintptr_t>(dest) % alignof(float4) == 0) {
            *reinterpret_cast<float4 *>(dest) = make_float4(values[axis][0], values[axis][1],
                                                            values[axis][2], values[axis][3]);
        } else {
#pragma unroll
            for (int j = 0; j < slice_items; ++j) {
                if (begin + j < valid)
                    dest[j] = values[axis][j];
            }
        }
    }
}

template<class Gap>
void decode_sliced_multiset(const Chunk &chunk, RunStarts starts, Axes<float> output, uint32_t *error) {
    const uint32_t blocks = superblocks(chunk.n);
    DeviceBuffer<SliceCounts> counts(blocks), offsets(blocks + 1);
    constexpr int slices_per_block = threads / warp_size;
    count_velocity_slices<<<(blocks + slices_per_block - 1) / slices_per_block, threads, 0, cuda_stream()>>>(
        starts, chunk.n, counts.get());
    cuda_check(cudaGetLastError());
    const SliceCounts total = scan_slices(counts.get(), offsets, blocks, AddSliceCounts{});
    if (total.segments != chunk.segments || (!chunk.gaps.token && total.gap_codes != chunk.gaps.codes.size()))
        throw std::runtime_error("Invalid HPZ file: velocity segment or gap code count");
    for (const Stream &stream : chunk.residuals) {
        if (total.first_codes != stream.codes.size())
            throw std::runtime_error("Invalid HPZ file: velocity residual code count");
    }

    const UploadedStream first0(chunk.residuals[0]), first1(chunk.residuals[1]), first2(chunk.residuals[2]);
    DeviceBuffer<Gap> raw_gaps(chunk.gaps.token ? chunk.n : 0);
    std::optional<UploadedStream> golomb;
    if (chunk.gaps.token) {
        DeviceBuffer<uint8_t> contexts(chunk.n);
        DeviceBuffer<uint16_t> sizes(blocks);
        prepare_gap_tokens<<<blocks, slice_threads, 0, cuda_stream()>>>(
            starts, static_cast<const uint32_t *>(nullptr), chunk.n,
            raw_gaps.get(), contexts.get(), sizes.get());
        cuda_check(cudaGetLastError());
        decode_token_stream(chunk.gaps, chunk.n, gap_token_contexts, sizes.get(), contexts.get(),
                            raw_gaps.get(), error);
        uint32_t bad;
        cuda_transfer(&bad, error, sizeof(bad), cudaMemcpyDeviceToHost);
        if (bad)
            throw std::runtime_error("Invalid HPZ file: malformed token gap stream");
    } else {
        golomb.emplace(chunk.gaps);
    }
    const VelocityStreamViews views{{first0.view(), first1.view(), first2.view()},
                                     golomb ? golomb->view() : StreamView{}};
    decode_velocity_slices<Gap><<<blocks, slice_threads, 0, cuda_stream()>>>(
        views, starts, chunk.n, chunk.velocity, offsets.get(), output, error, raw_gaps.get());
    cuda_check(cudaGetLastError());
}

} // namespace hpz::detail
