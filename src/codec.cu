#include "fast_tiles.cuh"
#include "pipeline.hpp"
#include "quantization.cuh"
#include "sliced_velocity.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace hpz::detail {
thread_local DeviceRangeObserver *device_range_observer = nullptr;

bool joint_candidate(const Fields &fields, const Options &options) {
    return !options.positions_only && options.mode == Mode::Fast && !options.domain &&
           options.selected_entropy() == Entropy::Golomb &&
           fields.n && fields.n <= INT32_MAX && (options.tile == 4096 || options.tile == 1024) &&
           options.chunk % options.tile == 0 && fields.n <= 65535ull * options.chunk;
}

// A zero-extended Morton field leaves one high Hilbert bit as the stable
// Lorenzo tie-breaker. The v1 verifier derives this order from the header.
void joint_order(PositionParams &pos, VelocityParams &vel) {
    pos.bits = 63;
    vel.key_bits = 1;
    vel.shift = 3 * vel.bits - 1;
}

struct HostOutput {
    std::vector<uint8_t> *owned;
    uint8_t *dst;
    size_t capacity;

    uint8_t *prepare(size_t bytes) const {
        if (owned) {
            owned->resize(bytes);
            return owned->data();
        }
        if (bytes > capacity)
            throw std::length_error("HPZ output buffer too small");
        return dst;
    }

    size_t finish(std::vector<uint8_t> file) const {
        const auto bytes = file.size();
        if (owned)
            *owned = std::move(file);
        else
            std::copy_n(file.data(), bytes, prepare(bytes));
        return bytes;
    }
};

size_t joint_host_archive(const Fields &, const Options &, HostOutput);

namespace {

template<class Key>
struct CellDelta {
    const Key *keys;
    uint32_t count;
    uint64_t mask;

    __device__ uint64_t operator()(uint32_t i) const {
        if (i % superblock == 0)
            return keys[i];
        return (uint64_t(keys[i]) - keys[i - 1] - 1) & mask;
    }
};

struct CountMinusOne {
    const uint32_t *counts;
    uint32_t count;

    __device__ uint32_t operator()(uint32_t i) const { return counts[i] - 1; }
};

__global__ void run_totals(const uint32_t *counts, uint32_t runs, uint32_t *totals) {
    using Reduce = cub::BlockReduce<uint32_t, superblock>;
    __shared__ typename Reduce::TempStorage storage;
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    const uint32_t sum = Reduce(storage).Sum(i < runs ? counts[i] : 0);
    if (threadIdx.x == 0)
        totals[blockIdx.x] = sum;
}

__global__ void make_row_ids(uint32_t n, uint32_t *rows) {
    for (uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; row < n; row += blockDim.x * gridDim.x)
        rows[row] = row;
}

template<class Key>
void sort_pairs(cub::DoubleBuffer<Key> &keys, cub::DoubleBuffer<uint32_t> &rows, uint32_t n,
                int key_bits) {
    make_row_ids<<<grid_size(n), threads, 0, cuda_stream()>>>(n, rows.Current());
    cuda_check(cudaGetLastError());
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, rows, n, 0, key_bits, cuda_stream());
    });
}

struct CellKey {
    int shift;

    template<class Key>
    __host__ __device__ Key operator()(Key key) const { return key >> shift; }
};

__global__ void exception_sizes(const uint8_t *masks, const uint32_t *sorted_rows, uint32_t n,
                                uint32_t *counts) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        counts[i] = __popc(masks[sorted_rows[i]]);
}

__global__ void collect_exceptions(Channels<const float> input, const uint8_t *masks,
                                   const uint32_t *sorted_rows, const uint32_t *offsets,
                                   uint32_t n, Exception *output) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const uint32_t row = sorted_rows[i];
        uint32_t mask = masks[row];
        uint32_t j = offsets[i];
        while (mask) {
            const uint8_t field = __ffs(mask) - 1;
            output[j++] = {i, field, input.data[field][row]};
            mask &= mask - 1;
        }
    }
}

std::vector<Exception> encode_exceptions(Channels<const float> input, const uint8_t *masks,
                                         const uint32_t *sorted_rows, uint32_t n) {
    DeviceBuffer<uint32_t> offsets(size_t(n) + 1);
    cuda_zero(offsets.get(), sizeof(uint32_t));
    uint32_t *counts = offsets.get() + 1;
    exception_sizes<<<grid_size(n), threads, 0, cuda_stream()>>>(masks, sorted_rows, n, counts);
    cuda_check(cudaGetLastError());
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::InclusiveSum(temp, bytes, counts, counts, n, cuda_stream());
    });
    uint32_t count;
    cuda_transfer(&count, offsets.get() + n, sizeof(count), cudaMemcpyDeviceToHost);
    DeviceBuffer<Exception> device(count);
    collect_exceptions<<<grid_size(n), threads, 0, cuda_stream()>>>(input, masks, sorted_rows, offsets.get(), n, device.get());
    cuda_check(cudaGetLastError());
    std::vector<Exception> exceptions(count);
    device.download(exceptions.data(), count);
    return exceptions;
}

template<class Key>
void encode_velocity(Chunk &chunk, const Key *keys, Axes<const float> input, const uint32_t *rows,
                     Entropy entropy, VelocityPlans plan = {}, OutputPreparation *preparation = nullptr) {
    if (chunk.scheme == Scheme::Multiset) {
        const bool token = entropy == Entropy::Token;
        if (chunk.velocity.key_bits <= 32)
            encode_velocity_slices<Key, uint32_t>(chunk, keys, plan, token, preparation);
        else
            encode_velocity_slices<Key, uint64_t>(chunk, keys, plan, token, preparation);
    } else if (chunk.scheme == Scheme::Lorenzo) {
        encode_lorenzo(chunk, input, rows);
    }
}

Chunk make_chunk(uint32_t n, PositionParams position, VelocityParams velocity) {
    Chunk chunk;
    chunk.n = n;
    chunk.position = position;
    chunk.velocity = velocity;
    if (velocity.bits)
        chunk.scheme = velocity.shift ? Scheme::Lorenzo : Scheme::Multiset;
    return chunk;
}

template<class Key>
Chunk encode_fast_chunk(Channels<const float> input, uint32_t n, Extent grid, PositionParams position,
                        VelocityParams velocity, uint32_t tile, Entropy entropy,
                        OutputPreparation *preparation = nullptr) {
    Chunk chunk = make_chunk(n, position, velocity);
    chunk.tile = tile;
    const bool multiset = chunk.scheme == Scheme::Multiset;
    // Keep full keys in shared memory for sorting. Only the velocity and one
    // cell-start bit need to survive the tile, including on an exception retry.
    const bool narrow = multiset && sizeof(Key) == 8 && velocity.key_bits < 32;
    DeviceBuffer<Key> keys(multiset && !narrow ? n : 0);
    DeviceBuffer<uint32_t> marked(narrow ? n : 0);
    // An empty plan lets encode_velocity_slices plan directly from the sorted keys.
    const bool separate = TileSort<Key, 4096, false, true>::separate_plan && tile == 4096;
    const uint32_t blocks = chunk.scheme == Scheme::Multiset && !separate ? superblocks(n) : 0;
    DeviceBuffer<uint8_t> velocity_codes(size_t(blocks) * velocity_plan_codes);
    DeviceBuffer<SliceLayout> velocity_layouts(blocks);
    const VelocityPlans plan{velocity_codes.get(), velocity_layouts.get(), marked.get()};
    std::optional<DeviceBuffer<uint32_t>> rows;
    std::optional<DeviceBuffer<uint8_t>> masks;
    auto row_ids = [&] { return rows ? rows->get() : nullptr; };
    uint32_t status = 0;
    {
        const PositionSlots slots(chunk);
        if (chunk.scheme != Scheme::Lorenzo)
            status = encode_tile_slots<Key, false>(input, chunk, grid, slots.view(), keys.get(), nullptr, nullptr, plan);
        if (chunk.scheme == Scheme::Lorenzo || (status & needs_exceptions)) {
            rows.emplace(n);
            masks.emplace(n);
            status = encode_tile_slots<Key, true>(input, chunk, grid, slots.view(), keys.get(),
                                                  row_ids(), masks->get(), plan);
        }
        slots.compact(chunk);
    }

    if (narrow)
        encode_velocity_slices<uint32_t, uint32_t, true>(chunk, marked.get(), plan,
                                                         entropy == Entropy::Token, preparation);
    else
        encode_velocity(chunk, keys.get(), input.group(3), row_ids(), entropy, plan, preparation);
    if (status & needs_exceptions)
        chunk.exceptions = encode_exceptions(input, masks->get(), row_ids(), n);
    return chunk;
}

template<class Key>
Chunk encode_chunk(Channels<const float> input, uint32_t n, Extent grid, PositionParams position,
                   VelocityParams velocity, Entropy entropy, OutputPreparation *preparation = nullptr) {
    Chunk chunk = make_chunk(n, position, velocity);

    DeviceBuffer<Key> keys_a(n), keys_b(n);
    DeviceBuffer<uint8_t> exception_masks(n);
    const uint32_t status = make_keys(input, n, grid, position, velocity, keys_a.get(),
                                      exception_masks.get());
    const bool has_exceptions = status & needs_exceptions;
    // Stable row IDs locate raw values after the sort and carry L-scheme velocities.
    const bool sort_row_ids = has_exceptions || chunk.scheme == Scheme::Lorenzo;
    DeviceBuffer<uint32_t> rows_a(sort_row_ids ? n : 0), rows_b(sort_row_ids ? n : 0);
    cub::DoubleBuffer<Key> keys(keys_a.get(), keys_b.get());
    cub::DoubleBuffer<uint32_t> rows(rows_a.get(), rows_b.get());
    const int key_bits = position.bits + velocity.key_bits;
    if (sort_row_ids) {
        sort_pairs(keys, rows, n, key_bits);
    } else {
        with_cub_storage([&](void *temp, size_t &bytes) {
            return cub::DeviceRadixSort::SortKeys(temp, bytes, keys, n, 0, key_bits, cuda_stream());
        });
    }

    DeviceBuffer<uint32_t> counts(n), device_runs(1);
    auto cell_keys = thrust::make_transform_iterator(keys.Current(), CellKey{velocity.key_bits});
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceRunLengthEncode::Encode(temp, bytes, cell_keys, keys.Alternate(),
                                                  counts.get(), device_runs.get(), n, cuda_stream());
    });
    device_runs.download(&chunk.runs, 1);

    const uint32_t blocks = superblocks(chunk.runs);
    DeviceBuffer<uint32_t> totals(blocks);
    run_totals<<<blocks, superblock, 0, cuda_stream()>>>(counts.get(), chunk.runs, totals.get());
    cuda_check(cudaGetLastError());
    chunk.totals.resize(blocks);
    totals.download(chunk.totals.data(), blocks);

    const uint64_t mask = (1ull << position.bits) - 1;
    const CellDelta<Key> cell_values{keys.Alternate(), chunk.runs, mask};
    const CountMinusOne count_values{counts.get(), chunk.runs};
    auto select_token = [](auto values) {
        return [values](Stream &stream, uint64_t budget) {
            using Values = decltype(values);
            try_token_stream<1>(stream, TokenInput<Values>{values, values.count, nullptr, nullptr}, budget);
        };
    };
    if (entropy == Entropy::Token) {
        chunk.cells = encode_stream<uint64_t>(cell_values, select_token(cell_values));
        chunk.counts = encode_stream<uint32_t>(count_values, select_token(count_values));
    } else {
        chunk.cells = encode_stream<uint64_t>(cell_values);
        chunk.counts = encode_stream<uint32_t>(count_values);
    }

    encode_velocity(chunk, keys.Current(), input.group(3), rows.Current(), entropy, {}, preparation);
    if (has_exceptions)
        chunk.exceptions = encode_exceptions(input, exception_masks.get(), rows.Current(), n);
    return chunk;
}

constexpr int position_decode_threads = 256;
constexpr int position_decode_items = superblock / position_decode_threads;

__global__ void __launch_bounds__(position_decode_threads, 3)
decode_positions(StreamView cells, StreamView counts, const uint64_t *particle_offsets,
                 uint32_t runs, const uint16_t *tile_runs, const uint32_t *tile_codes,
                 PositionParams params, Axes<float> xyz, uint32_t *run_starts,
                 uint32_t *error, const uint64_t *token_cells, const uint32_t *token_counts) {
    __shared__ GolombDecode<position_decode_threads> shared;
    using Scan = cub::BlockScan<unsigned long long, position_decode_threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ uint32_t ends[superblock];
    __shared__ float values[3][superblock];

    const uint32_t sb = blockIdx.x;
    const uint32_t begin = threadIdx.x * position_decode_items;
    const uint32_t valid_runs = tile_runs ? tile_runs[sb] : min(uint32_t(superblock), runs - sb * superblock);
    const uint32_t encoded_runs = tile_runs ? valid_runs : superblock;
    const uint64_t base = particle_offsets[sb];
    const uint32_t expected = particle_offsets[sb + 1] - base;
    const uint64_t mask = (1ull << params.bits) - 1;
    const uint32_t code_offset = tile_codes ? tile_codes[sb] : sb * codes_per_superblock;
    uint64_t delta[position_decode_items];
    uint32_t count[position_decode_items];
    if ((!token_cells && !decode_items(cells, code_offset, encoded_runs, shared, delta)) ||
        (!token_counts && !decode_items(counts, code_offset, encoded_runs, shared, count))) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }

    unsigned long long increments[position_decode_items], counts_wide[position_decode_items];
    bool invalid_cell = false;
#pragma unroll
    for (int j = 0; j < position_decode_items; ++j) {
        const bool valid = begin + j < valid_runs;
        if (valid && token_cells)
            delta[j] = token_cells[sb * superblock + begin + j];
        if (valid && token_counts)
            count[j] = token_counts[sb * superblock + begin + j];
        invalid_cell |= valid && (count[j] >= expected || delta[j] > mask);
        increments[j] = valid ? delta[j] + (begin + j != 0) : 0;
        counts_wide[j] = valid ? uint64_t(count[j]) + 1 : 0;
    }
    if (__syncthreads_or(invalid_cell)) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }

    unsigned long long key[position_decode_items], end[position_decode_items], total;
    Scan(scan).InclusiveSum(increments, key);
    __syncthreads();
    Scan(scan).InclusiveSum(counts_wide, end, total);
#pragma unroll
    for (int j = 0; j < position_decode_items; ++j) {
        if (begin + j < valid_runs) {
            const uint64_t cell_key = key[j] & mask;
            for (int axis = 0; axis < 3; ++axis) {
                const uint32_t cell = compact_bits(cell_key >> axis);
                const float value = reconstruct_position(cell, params, axis);
                invalid_cell |= cell > params.cmax[axis] || !isfinite(value);
                values[axis][begin + j] = value;
            }
        }
    }
    if (__syncthreads_or(invalid_cell) || total != expected) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }
#pragma unroll
    for (int j = 0; j < position_decode_items; ++j) {
        if (begin + j < valid_runs) {
            ends[begin + j] = end[j];
            if (run_starts) {
                const uint64_t row = base + end[j] - counts_wide[j];
                atomicOr(run_starts + row / 32, 1u << (row & 31));
            }
        }
    }
    __syncthreads();

    for (uint32_t i = begin; i < expected; i += superblock) {
        int lo = 0;
        int hi = valid_runs - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (ends[mid] > i)
                hi = mid;
            else
                lo = mid + 1;
        }
        const uint32_t group_size = min(uint32_t(position_decode_items), expected - i);
        float block[3][position_decode_items];
        int run = lo;
#pragma unroll
        for (int j = 0; j < position_decode_items; ++j) {
            if (j < group_size) {
                while (i + j >= ends[run])
                    ++run;
                for (int axis = 0; axis < 3; ++axis)
                    block[axis][j] = values[axis][run];
            }
        }
        for (int axis = 0; axis < 3; ++axis) {
            float *dest = xyz.data[axis] + base + i;
            if (group_size == position_decode_items && reinterpret_cast<uintptr_t>(dest) % alignof(float4) == 0) {
                const float *data = block[axis];
                *reinterpret_cast<float4 *>(dest) = make_float4(data[0], data[1], data[2], data[3]);
            } else {
                for (int j = 0; j < group_size; ++j)
                    dest[j] = block[axis][j];
            }
        }
    }
}

__global__ void apply_exceptions(const Exception *exceptions, uint32_t count, Channels<float> output) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        const Exception patch = exceptions[i];
        output.data[patch.field][patch.row] = patch.value;
    }
}

__global__ void verify_rows(Channels<const float> original, Channels<float> output, uint32_t n,
                            const uint32_t *sorted_rows, PositionParams position, VelocityParams velocity,
                            uint32_t *first_bad) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const uint32_t row = sorted_rows[i];
        const int channels = velocity.bits ? 6 : 3;
        for (int axis = 0; axis < channels; ++axis) {
            const double difference = fabs(double(original.data[axis][row]) - output.data[axis][i]);
            const float bound = axis < 3 ? position.bound[axis] : velocity.bound[axis - 3];
            if (!(difference <= bound))
                atomicMin(first_bad, i * 6 + axis);
        }
    }
}

struct MergeFieldErrors {
    __host__ __device__ FieldErrors operator()(FieldErrors a, FieldErrors b) const {
        return {a.maximum_error > b.maximum_error ? a.maximum_error : b.maximum_error,
                a.squared_error_sum + b.squared_error_sum,
                a.minimum < b.minimum ? a.minimum : b.minimum,
                a.maximum > b.maximum ? a.maximum : b.maximum, a.over_bound + b.over_bound};
    }
};

__global__ void measure_errors(Channels<const float> original, Channels<float> output, uint32_t n,
                               const uint32_t *sorted_rows, PositionParams position, VelocityParams velocity,
                               uint32_t *first_bad, FieldErrors *errors) {
    using Reduce = cub::BlockReduce<FieldErrors, threads>;
    __shared__ typename Reduce::TempStorage storage;
    const uint32_t axis = blockIdx.y;
    const double bound = axis < 3 ? position.bound[axis] : velocity.bound[axis - 3];
    FieldErrors local;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const float source = original.data[axis][sorted_rows[i]];
        const double error = fabs(double(source) - output.data[axis][i]);
        const bool over = !(error <= bound);
        if (over)
            atomicMin(first_bad, i * 6 + axis);
        local = MergeFieldErrors{}(local, {error, error * error, source, source, uint64_t(over)});
    }
    const auto reduced = Reduce(storage).Reduce(local, MergeFieldErrors{});
    if (threadIdx.x == 0)
        errors[axis * gridDim.x + blockIdx.x] = reduced;
}

struct TileOffset {
    uint32_t tile, n;

    __host__ __device__ uint32_t operator()(uint32_t i) const {
        const uint32_t offset = i * tile;
        return offset < n ? offset : n;
    }
};

template<class Key>
void sort_tile_pairs(cub::DoubleBuffer<Key> &keys, cub::DoubleBuffer<uint32_t> &rows,
                     uint32_t n, uint32_t tile, int key_bits) {
    make_row_ids<<<grid_size(n), threads, 0, cuda_stream()>>>(n, rows.Current());
    cuda_check(cudaGetLastError());
    const auto offsets = thrust::make_transform_iterator(thrust::make_counting_iterator(uint32_t(0)),
                                                         TileOffset{tile, n});
    const uint32_t tiles = (n + tile - 1) / tile;
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceSegmentedRadixSort::SortPairs(temp, bytes, keys, rows, n, tiles,
                                                        offsets, offsets + 1, 0, key_bits, cuda_stream());
    });
}

template<class Key>
void verify_chunk(const Chunk &chunk, Channels<const float> original, Channels<float> output,
                  std::array<FieldErrors, 6> *report) {
    PositionParams position = chunk.position;
    VelocityParams velocity = chunk.velocity;
    Extent extent;
    for (int axis = 0; axis < 3; ++axis) {
        extent.hi[axis] = std::numeric_limits<float>::max();
        if (position.step[axis])
            position.inv[axis] = static_cast<float>(1.0 / position.step[axis]);
        if (velocity.step[axis])
            velocity.inv[axis] = static_cast<float>(1.0 / velocity.step[axis]);
    }
    DeviceBuffer<Key> keys_a(chunk.n), keys_b(chunk.n);
    DeviceBuffer<uint32_t> rows_a(chunk.n), rows_b(chunk.n), first_bad(1);
    make_keys(original, chunk.n, extent, position, velocity, keys_a.get(), nullptr);
    cub::DoubleBuffer<Key> keys(keys_a.get(), keys_b.get());
    cub::DoubleBuffer<uint32_t> rows(rows_a.get(), rows_b.get());
    if (chunk.tile)
        sort_tile_pairs(keys, rows, chunk.n, chunk.tile, position.bits + velocity.key_bits);
    else
        sort_pairs(keys, rows, chunk.n, position.bits + velocity.key_bits);

    cuda_check(cudaMemsetAsync(first_bad.get(), 0xff, sizeof(uint32_t), cuda_stream()));
    const uint32_t blocks = grid_size(chunk.n);
    if (report) {
        const int fields = chunk.scheme == Scheme::Position ? 3 : 6;
        std::vector<FieldErrors> partial(size_t(blocks) * fields);
        DeviceBuffer<FieldErrors> errors(partial.size());
        measure_errors<<<dim3(blocks, fields), threads, 0, cuda_stream()>>>(
            original, output, chunk.n, rows.Current(), position, velocity, first_bad.get(), errors.get());
        cuda_check(cudaGetLastError());
        errors.download(partial.data(), partial.size());
        for (int axis = 0; axis < fields; ++axis) {
            for (uint32_t i = 0; i < blocks; ++i)
                (*report)[axis] = MergeFieldErrors{}((*report)[axis], partial[axis * blocks + i]);
        }
    } else {
        verify_rows<<<blocks, threads, 0, cuda_stream()>>>(
            original, output, chunk.n, rows.Current(), position, velocity, first_bad.get());
        cuda_check(cudaGetLastError());
    }
    uint32_t failure;
    first_bad.download(&failure, 1);
    if (failure != UINT32_MAX) {
        const char *names[] = {"x", "y", "z", "vx", "vy", "vz"};
        throw std::runtime_error("Verification failed at chunk row " + std::to_string(failure / 6) +
                                 " in field " + names[failure % 6]);
    }
}

void decode_chunk(const Chunk &chunk, Channels<float> output, bool on_device,
                  const Channels<const float> *original, std::array<FieldErrors, 6> *report = nullptr) {
    const bool multiset = chunk.scheme == Scheme::Multiset;
    const int channels = chunk.scheme == Scheme::Position ? 3 : 6;
    DeviceBuffer<uint32_t> flags(multiset ? (chunk.n + 31) / 32 : 0);
    if (multiset)
        cuda_zero(flags.get(), size_t((chunk.n + 31) / 32) * sizeof(uint32_t));

    const auto particle_offsets = offsets(chunk.totals);
    DeviceBuffer<uint64_t> particle_starts(particle_offsets.size());
    particle_starts.upload(particle_offsets.data(), particle_offsets.size());
    DeviceBuffer<float> device_output(on_device ? 0 : size_t(chunk.n) * channels);
    Channels<float> decoded = output;
    const size_t axis_bytes = size_t(chunk.n) * sizeof(float);
    if (!on_device) {
        for (int axis = 0; axis < channels; ++axis)
            decoded.data[axis] = device_output.get() + size_t(chunk.n) * axis;
    }
    DeviceBuffer<uint32_t> error(1);
    cuda_zero(error.get(), sizeof(uint32_t));
    {
        std::optional<UploadedStream> cells, counts;
        DeviceBuffer<uint64_t> token_cells(chunk.cells.token ? chunk.runs : 0);
        DeviceBuffer<uint32_t> token_counts(chunk.counts.token ? chunk.runs : 0);
        if (chunk.cells.token)
            decode_token_stream(chunk.cells, chunk.runs, 1, nullptr, nullptr, token_cells.get(), error.get());
        else
            cells.emplace(chunk.cells);
        if (chunk.counts.token)
            decode_token_stream(chunk.counts, chunk.runs, 1, nullptr, nullptr, token_counts.get(), error.get());
        else
            counts.emplace(chunk.counts);
        if (chunk.cells.token || chunk.counts.token)
            check_decode_error(error, "Invalid HPZ file: malformed token position stream");
        DeviceBuffer<uint16_t> run_counts(chunk.tile_runs.size());
        DeviceBuffer<uint32_t> code_starts(chunk.tile_runs.size());
        if (chunk.tile) {
            std::vector<uint32_t> starts;
            starts.reserve(chunk.tile_runs.size());
            uint32_t offset = 0;
            for (uint16_t runs : chunk.tile_runs) {
                starts.push_back(offset);
                offset += (runs + warp_size - 1) / warp_size;
            }
            run_counts.upload(chunk.tile_runs.data(), chunk.tile_runs.size());
            code_starts.upload(starts.data(), starts.size());
        }
        decode_positions<<<chunk.totals.size(), position_decode_threads, 0, cuda_stream()>>>(
            cells ? cells->view() : StreamView{}, counts ? counts->view() : StreamView{},
            particle_starts.get(), chunk.runs, run_counts.get(), code_starts.get(), chunk.position,
            decoded.group(0), flags.get(), error.get(), token_cells.get(), token_counts.get());
        cuda_check(cudaGetLastError());
        check_decode_error(error, "Invalid HPZ file: malformed position stream");
    }
    if (chunk.sliced_velocities) {
        if (chunk.velocity.key_bits <= 32)
            decode_sliced_multiset<uint32_t>(chunk, RunStarts{flags.get()}, decoded.group(3), error.get());
        else
            decode_sliced_multiset<uint64_t>(chunk, RunStarts{flags.get()}, decoded.group(3), error.get());
    } else if (multiset) {
        if (chunk.velocity.key_bits <= 32)
            decode_multiset<uint32_t>(chunk, RunStarts{flags.get()}, decoded.group(3), error);
        else
            decode_multiset<uint64_t>(chunk, RunStarts{flags.get()}, decoded.group(3), error);
    } else if (chunk.scheme == Scheme::Lorenzo) {
        decode_lorenzo(chunk, decoded.group(3), error.get());
    }
    if (channels == 6)
        check_decode_error(error, "Invalid HPZ file: malformed velocity stream");

    if (!chunk.exceptions.empty()) {
        const uint32_t count = static_cast<uint32_t>(chunk.exceptions.size());
        DeviceBuffer<Exception> exceptions(count);
        exceptions.upload(chunk.exceptions.data(), count);
        apply_exceptions<<<grid_size(count), threads, 0, cuda_stream()>>>(exceptions.get(), count, decoded);
        cuda_check(cudaGetLastError());
        cuda_check(cudaStreamSynchronize(cuda_stream()));
    }

    if (original) {
        if (chunk.position.bits + chunk.velocity.key_bits <= 32)
            verify_chunk<uint32_t>(chunk, *original, decoded, report);
        else
            verify_chunk<uint64_t>(chunk, *original, decoded, report);
    }

    if (!on_device) {
        for (int axis = 0; axis < channels; ++axis)
            cuda_check(cudaMemcpyAsync(output.data[axis], decoded.data[axis], axis_bytes,
                                       cudaMemcpyDeviceToHost, cuda_stream()));
        cuda_check(cudaStreamSynchronize(cuda_stream()));
    }
}

void validate_inputs(const Fields &fields, int channels) {
    if (!fields.x || !fields.y || !fields.z || (channels == 6 && (!fields.vx || !fields.vy || !fields.vz)))
        throw std::invalid_argument(channels == 3 ? "Three position input arrays are required" :
                                                   "Three position and three velocity input arrays are required");
}

Channels<float> output_channels(float *out[6], int channels, size_t offset) {
    if (!out)
        throw std::invalid_argument("Particle output arrays are required");
    Channels<float> result;
    for (int axis = 0; axis < channels; ++axis) {
        if (!out[axis])
            throw std::invalid_argument("An output array is missing for a particle field");
        result.data[axis] = out[axis] + offset;
    }
    return result;
}

void validate_stream_count(int streams) {
    if (streams < 1)
        throw std::invalid_argument("CUDA stream count must be positive");
}

void measure_storage(const Chunk &chunk, VerificationStats &stats) {
    stats.position_bytes = stream_bytes(chunk.cells) + stream_bytes(chunk.counts) +
                           chunk.totals.size() * sizeof(uint32_t) +
                           chunk.tile_runs.size() * sizeof(uint16_t);
    stats.velocity_bytes = stream_bytes(chunk.gaps);
    for (const Stream &stream : chunk.residuals)
        stats.velocity_bytes += stream_bytes(stream);
    for (const Exception &exception : chunk.exceptions) {
        const uint64_t bytes = sizeof(exception.row) + sizeof(exception.field) + sizeof(exception.value);
        (exception.field < 3 ? stats.position_bytes : stats.velocity_bytes) += bytes;
    }
}

void decompress_all(const uint8_t *buf, size_t len, float *out[6], bool on_device,
                    const Fields *original, int streams, VerificationStats *report = nullptr) {
    validate_stream_count(streams);
    const Directory directory = read_directory(buf, len);
    if (original && original->n != directory.particles)
        throw std::invalid_argument("Original particle count differs from the HPZ file");
    if (report) {
        *report = {};
        report->particles = directory.particles;
        report->metadata_bytes = len;
    }
    if (!directory.particles)
        return;
    if (directory.particles > SIZE_MAX / sizeof(float))
        throw std::invalid_argument("Particle count exceeds the supported output size");
    const int channels = directory.positions_only ? 3 : 6;
    if (original)
        validate_inputs(*original, channels);

    std::vector<size_t> starts;
    starts.reserve(directory.chunks.size());
    size_t offset = 0;
    for (const ChunkEntry &entry : directory.chunks) {
        starts.push_back(offset);
        offset += entry.n;
    }

    int device;
    cuda_check(cudaGetDevice(&device));
    if (on_device || (original && original->on_device))
        cuda_check(cudaStreamSynchronize(nullptr));
    const int concurrency = static_cast<int>(std::min<size_t>(streams, directory.chunks.size()));
    with_allocation_retry(concurrency, [&](int workers) {
        VerificationStats total;
        total.particles = directory.particles;
        total.metadata_bytes = len;
        process_chunks(directory.chunks.size(), workers, device, [&](size_t index) {
            const auto chunk = read_chunk(buf, directory.chunks[index], directory.positions_only);
            const Channels<float> output = output_channels(out, channels, starts[index]);
            VerificationStats partial;
            if (original) {
                const InputChunk input(*original, starts[index], chunk.n, channels);
                const auto view = input.view();
                decode_chunk(chunk, output, on_device, &view, report ? &partial.fields : nullptr);
            } else {
                decode_chunk(chunk, output, on_device, nullptr);
            }
            if (report)
                measure_storage(chunk, partial);
            return partial;
        }, [&](size_t, const VerificationStats &partial) {
            if (report) {
                total.position_bytes += partial.position_bytes;
                total.velocity_bytes += partial.velocity_bytes;
                for (int i = 0; i < channels; ++i)
                    total.fields[i] = MergeFieldErrors{}(total.fields[i], partial.fields[i]);
            }
        });
        if (report) {
            total.metadata_bytes -= total.position_bytes + total.velocity_bytes;
            *report = total;
        }
    });
}

} // namespace
} // namespace hpz::detail

namespace hpz {

namespace {

enum class HostPlan { Stream, Split, Resident };

// The owner of the first upload becomes slot zero during encoding. No
// additional chunk buffer is needed for the range pass.
struct FirstChunk {
    std::unique_ptr<detail::ExecutionStream> stream;
    Fields device;
};

detail::Extent split_extent(const Fields &fields, uint32_t count, int channels, FirstChunk &first) {
    using namespace detail;
    const Fields tail{fields.x + count, fields.y + count, fields.z + count,
                      channels == 6 ? fields.vx + count : nullptr,
                      channels == 6 ? fields.vy + count : nullptr,
                      channels == 6 ? fields.vz + count : nullptr, fields.n - count};
    first.stream = std::make_unique<ExecutionStream>();
    const StreamBinding binding(*first.stream);
    auto pending = std::async(std::launch::async | std::launch::deferred, measure_host_extent, tail, 0, channels);
    first.device = InputChunk(fields, 0, count, channels).device_fields(count);
    Extent head = measure_extent(first.device, count, 0, channels);
    const Extent rest = pending.get();
    // Both scans reject nonfinite values. Preserve the ordered-bit tie
    // break for -0 and +0 even when they fall in different partitions.
    const auto less = [](float a, float b) {
        return a < b || (a == b && std::signbit(a) && !std::signbit(b));
    };
    for (int axis = 0; axis < channels; ++axis) {
        head.lo[axis] = std::min(head.lo[axis], rest.lo[axis], less);
        head.hi[axis] = std::max(head.hi[axis], rest.hi[axis], less);
    }
    return head;
}

std::vector<uint8_t> compress_input(const Fields &fields, const Options &options,
                                    const detail::Extent &domain, uint32_t chunks,
                                    int channels, bool host_pipeline, HostPlan plan) {
    using namespace detail;
    const bool skip_positions = options.domain && options.eb_mode == EbMode::Abs;
    FirstChunk first;
    const Extent measured = [&] {
        if (plan == HostPlan::Split) {
            try {
                return split_extent(fields, options.chunk, channels, first);
            } catch (const CudaError &error) {
                if (error.code != cudaErrorMemoryAllocation)
                    throw;
                first = {};
                cudaGetLastError();
                host_pipeline = false;
            }
        }
        if (!fields.on_device)
            return measure_host_extent(fields, skip_positions ? 3 : 0, channels);
        // A staged snapshot is already bound to its upload stream.
        if (plan == HostPlan::Resident)
            return measure_extent(fields, options.chunk, skip_positions ? 3 : 0, channels);
        ExecutionStream stream;
        const StreamBinding binding(stream);
        return measure_extent(fields, options.chunk, skip_positions ? 3 : 0, channels);
    }();
    Extent grid = measured;
    if (options.domain) {
        std::copy_n(domain.lo, 3, grid.lo);
        std::copy_n(domain.hi, 3, grid.hi);
    }
    const auto pos_bounds = field_bounds(measured, 0, options.eb_mode, options.eps_pos);
    PositionParams position = make_position_params(grid, pos_bounds);
    VelocityParams velocity;
    if (!options.positions_only) {
        const auto vel_bounds = field_bounds(measured, 3, options.eb_mode, options.eps_vel);
        velocity = make_velocity_params(measured, vel_bounds, position.bits);
        if (velocity.shift && position.bits <= 51 && joint_candidate(fields, options))
            joint_order(position, velocity);
    }

    const auto entropy = options.selected_entropy();
    const int concurrency = static_cast<int>(std::min<uint64_t>(options.streams, chunks));
    auto encode_file = [&](int workers, bool prefetch) {
        // Transfer ownership only on the first attempt. An allocation
        // retry cannot read the previous attempt's device pointers.
        const bool prepared = bool(first.stream);
        auto file = begin_file(options, fields.n, chunks);
        // Join any outstanding checksum before destroying the archive on error.
        PendingChunkCrc pending_crc;
        const bool streamed = !fields.on_device && options.mode == Mode::Fast && workers > 1;
        OutputPreparation output_preparation(file, chunks, workers == 1 || streamed);
        auto make_input = [&](size_t index) {
            const uint64_t offset = uint64_t(index) * options.chunk;
            const uint32_t count = std::min<uint64_t>(options.chunk, fields.n - offset);
            return InputChunk(fields, offset, count, channels);
        };
        std::unique_ptr<ExecutionStream> uploads[2];
        auto upload = [&](size_t index) {
            DeviceGuard guard(options.device);
            const StreamBinding binding(*uploads[index % 2]);
            auto input = make_input(index);
            cuda_check(cudaStreamSynchronize(cuda_stream()));
            return input;
        };
        // A pending task is joined before its streams and captures are destroyed.
        std::future<InputChunk> pending;
        if (prefetch) {
            uploads[0] = prepared ? std::move(first.stream) : std::make_unique<ExecutionStream>();
            uploads[1] = std::make_unique<ExecutionStream>();
            if (!prepared)
                pending = std::async(std::launch::async | std::launch::deferred, upload, 0);
        }
        process_chunks(chunks, workers, options.device, [&](size_t i) {
            const uint64_t offset = uint64_t(i) * options.chunk;
            const uint32_t n = std::min<uint64_t>(options.chunk, fields.n - offset);
            const InputChunk input = prepared && i == 0 ? InputChunk(first.device, 0, n, channels) :
                                     prefetch ? pending.get() : make_input(i);
            if (prefetch && i + 1 < chunks)
                pending = std::async(std::launch::async | std::launch::deferred, upload, i + 1);
            OutputPreparation *preparation = workers == 1 || i == 0 ? &output_preparation : nullptr;
            if (preparation)
                preparation->begin(static_cast<uint32_t>(i));
            if (options.mode == Mode::Fast) {
                return position.bits + velocity.key_bits <= 32 ?
                    encode_fast_chunk<uint32_t>(input.view(), n, grid, position, velocity, options.tile, entropy, preparation) :
                    encode_fast_chunk<uint64_t>(input.view(), n, grid, position, velocity, options.tile, entropy, preparation);
            }
            return position.bits + velocity.key_bits <= 32 ?
                encode_chunk<uint32_t>(input.view(), n, grid, position, velocity, entropy, preparation) :
                encode_chunk<uint64_t>(input.view(), n, grid, position, velocity, entropy, preparation);
        }, [&](size_t i, const Chunk &chunk) {
            OutputPreparation *preparation = streamed || workers == 1 || i == 0 ? &output_preparation : nullptr;
            append_chunk(file, static_cast<uint32_t>(i), chunks, chunk,
                         streamed || prefetch || (host_pipeline && fields.on_device) ? &pending_crc : nullptr,
                         preparation);
            // Only the ordered consumer may extend the vector after chunk zero.
            if (streamed && i + 1 < chunks && fields.n - (i + 1) * options.chunk >= options.chunk)
                output_preparation.begin(static_cast<uint32_t>(i + 1));
            // Finish all input readers before the next iteration can reuse this slot.
            if (prefetch)
                cuda_check(cudaStreamSynchronize(cuda_stream()));
        }, std::move(first.stream), streamed);
        return file;
    };

    if (host_pipeline && plan == HostPlan::Split) {
        try {
            return encode_file(1, true);
        } catch (const CudaError &error) {
            if (error.code != cudaErrorMemoryAllocation)
                throw;
            cudaGetLastError();
            // Retry the complete archive with one input buffer and the same global extent.
            return encode_file(1, false);
        }
    }
    return with_allocation_retry(concurrency, [&](int workers) { return encode_file(workers, false); });
}

HostPlan host_plan(uint64_t rows, uint32_t chunks, int channels, const Options &options, bool prefetch) {
    size_t free_bytes, total_bytes;
    detail::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes));
    // Keep room for active chunks and HIGH's radix-sort workspace. The
    // estimate screens out oversized snapshots before any transfer. Actual
    // workspace can vary with the input, including the number of exceptions.
    const unsigned workers = std::min<uint32_t>(options.streams, chunks);
    const uint64_t active_rows = std::min(rows, uint64_t(workers) * options.chunk);
    const uint64_t bytes_per_active_row = options.mode == Mode::High ? 64 : 32;
    const uint64_t workspace = workers * (64ull << 20) + bytes_per_active_row * active_rows;
    const size_t input_bytes_per_row = channels * sizeof(float);
    if (free_bytes <= workspace)
        return HostPlan::Stream;
    const uint64_t capacity = (free_bytes - workspace) / input_bytes_per_row;
    // Multi-stream FAST XYZ can overlap uploads with encoding once the
    // first batch is full. Avoid serializing all transfers ahead of it.
    if (channels == 3 && options.mode == Mode::Fast && workers > 1 &&
        chunks > workers && active_rows <= capacity)
        return HostPlan::Split;
    if (rows <= capacity)
        return HostPlan::Resident;

    // Split only when the existing slots fit, and the CPU has at least
    // one more chunk to scan concurrently with the first upload.
    const uint64_t slots = prefetch ? 2 : workers;
    if (channels == 6 && !(options.domain && options.eb_mode == EbMode::Abs) &&
        rows >= 2ull * options.chunk && slots * options.chunk <= capacity)
        return HostPlan::Split;
    return HostPlan::Stream;
}

} // namespace

static void validate_compression(const Fields &fields, const Options &options, detail::Extent &domain) {
    using namespace detail;
    if (options.store_order)
        throw std::invalid_argument("HPZ compression uses codec order");
    if (options.mode != Mode::High && options.mode != Mode::Fast)
        throw std::invalid_argument("Unknown compression mode");
    if (options.selected_entropy() != Entropy::Golomb && options.selected_entropy() != Entropy::Token)
        throw std::invalid_argument("Unknown entropy mode");
    if (options.mode == Mode::Fast && !supported_tile(options.tile))
        throw std::invalid_argument("FAST tile size must be 1024, 2048, or 4096");
    if (options.eb_mode != EbMode::Abs && options.eb_mode != EbMode::Rel && options.eb_mode != EbMode::RelMin)
        throw std::invalid_argument("Unknown error-bound mode");
    if (!std::isfinite(options.eps_pos) || options.eps_pos < 0 ||
        (!options.positions_only && (!std::isfinite(options.eps_vel) || options.eps_vel < 0)))
        throw std::invalid_argument("Particle error bounds must be finite and nonnegative");
    if (options.chunk < min_chunk || options.chunk > max_chunk)
        throw std::invalid_argument("Chunk size must be in [1048576, 268435456]");
    const uint64_t chunks = fields.n / options.chunk + (fields.n % options.chunk != 0);
    if (chunks > UINT32_MAX || fields.n > SIZE_MAX / sizeof(float))
        throw std::invalid_argument("Particle count exceeds the supported range");

    validate_stream_count(options.streams);
    if (options.domain)
        apply_domain(domain, *options.domain);
    if (fields.n)
        validate_inputs(fields, options.positions_only ? 3 : 6);
}

static size_t compress_impl(const Fields &fields, const Options &options, detail::HostOutput output) {
    using namespace detail;
    Extent domain;
    validate_compression(fields, options, domain);
    const uint64_t chunks = fields.n / options.chunk + (fields.n % options.chunk != 0);
    if (!fields.n)
        return output.finish(begin_file(options, 0, 0));
    const int channels = options.positions_only ? 3 : 6;

    const DeviceGuard device(options.device);
    if (fields.on_device)
        cuda_check(cudaStreamSynchronize(nullptr));
    const bool host_pipeline = !fields.on_device && channels == 6 && chunks > 1 &&
                               options.streams == 1 && options.mode == Mode::Fast &&
                               options.entropy != Entropy::Golomb && options.eb_mode == EbMode::Rel &&
                               options.tile == 4096;
    const auto chunk_count = static_cast<uint32_t>(chunks);
    const bool needs_extent = !(channels == 3 && options.domain && options.eb_mode == EbMode::Abs);
    const auto plan = !fields.on_device && needs_extent ?
        host_plan(fields.n, chunk_count, channels, options, host_pipeline) : HostPlan::Stream;
    if (plan == HostPlan::Resident) {
        try {
            ExecutionStream stream;
            const StreamBinding binding(stream);
            const InputChunk input(fields, 0, static_cast<size_t>(fields.n), channels);
            if (joint_candidate(fields, options)) {
                const auto bytes = joint_host_archive(input.device_fields(fields.n), options, output);
                if (bytes)
                    return bytes;
            }
            return output.finish(compress_input(input.device_fields(fields.n), options, domain, chunk_count,
                                                channels, host_pipeline, plan));
        } catch (const CudaError &error) {
            if (error.code != cudaErrorMemoryAllocation)
                throw;
            // Release the staged input before retrying with bounded chunk buffers.
            cudaGetLastError();
        }
    }
    return output.finish(compress_input(fields, options, domain, chunk_count, channels, host_pipeline,
                                        plan == HostPlan::Split ? plan : HostPlan::Stream));
}

std::vector<uint8_t> compress(const Fields &fields, const Options &options) {
    std::vector<uint8_t> file;
    compress_impl(fields, options, {&file, nullptr, 0});
    return file;
}

size_t compress_into(const Fields &fields, const Options &options, uint8_t *dst, size_t capacity) {
    if (!dst)
        throw std::invalid_argument("HPZ output buffer must not be null");
    return compress_impl(fields, options, {nullptr, dst, capacity});
}

void decompress(const uint8_t *buf, size_t len, float *out[6], bool out_on_device) {
    decompress(buf, len, out, out_on_device, Options{}.streams);
}

void decompress(const uint8_t *buf, size_t len, float *out[6], bool out_on_device, int streams) {
    detail::decompress_all(buf, len, out, out_on_device, nullptr, streams);
}

size_t decompress_chunk(const uint8_t *buf, size_t len, uint32_t index, float *out[6]) {
    using namespace detail;
    const Directory directory = read_directory(buf, len);
    if (index >= directory.chunks.size())
        throw std::out_of_range("Chunk index is outside the HPZ file");
    const auto chunk = read_chunk(buf, directory.chunks[index], directory.positions_only);
    const int channels = directory.positions_only ? 3 : 6;
    ExecutionStream stream;
    const StreamBinding binding(stream);
    decode_chunk(chunk, output_channels(out, channels, 0), false, nullptr);
    return chunk.n;
}

void decompress_verified(const uint8_t *buf, size_t len, const Fields &original, float *out[6]) {
    decompress_verified(buf, len, original, out, Options{}.streams);
}

void decompress_verified(const uint8_t *buf, size_t len, const Fields &original, float *out[6], int streams) {
    detail::decompress_all(buf, len, out, false, &original, streams);
}

VerificationStats decompress_with_stats(const uint8_t *buf, size_t len, const Fields &original,
                                        float *out[6], int streams) {
    VerificationStats stats;
    detail::decompress_all(buf, len, out, false, &original, streams, &stats);
    return stats;
}

} // namespace hpz

#include "device_archive.cuh"
