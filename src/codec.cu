#include "quantization.cuh"
#include "velocity.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>

namespace hpz::detail {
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
    make_row_ids<<<grid_size(n), threads>>>(n, rows.Current());
    cuda_check(cudaGetLastError());
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, rows, n, 0, key_bits);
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
    cuda_check(cudaMemset(offsets.get(), 0, sizeof(uint32_t)));
    uint32_t *counts = offsets.get() + 1;
    exception_sizes<<<grid_size(n), threads>>>(masks, sorted_rows, n, counts);
    cuda_check(cudaGetLastError());
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::InclusiveSum(temp, bytes, counts, counts, n);
    });
    uint32_t count;
    cuda_check(cudaMemcpy(&count, offsets.get() + n, sizeof(count), cudaMemcpyDeviceToHost));
    DeviceBuffer<Exception> device(count);
    collect_exceptions<<<grid_size(n), threads>>>(input, masks, sorted_rows, offsets.get(), n, device.get());
    cuda_check(cudaGetLastError());
    std::vector<Exception> exceptions(count);
    device.download(exceptions.data(), count);
    return exceptions;
}

template<class Key>
Chunk encode_chunk(Channels<const float> input, uint32_t n, Extent grid, PositionParams position,
                   VelocityParams velocity) {
    Chunk chunk;
    chunk.n = n;
    chunk.position = position;
    chunk.velocity = velocity;
    if (velocity.bits)
        chunk.scheme = velocity.shift ? Scheme::Lorenzo : Scheme::Multiset;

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
            return cub::DeviceRadixSort::SortKeys(temp, bytes, keys, n, 0, key_bits);
        });
    }

    DeviceBuffer<uint32_t> counts(n), device_runs(1);
    auto cell_keys = thrust::make_transform_iterator(keys.Current(), CellKey{velocity.key_bits});
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceRunLengthEncode::Encode(temp, bytes, cell_keys, keys.Alternate(),
                                                  counts.get(), device_runs.get(), n);
    });
    device_runs.download(&chunk.runs, 1);

    const uint32_t blocks = superblocks(chunk.runs);
    DeviceBuffer<uint32_t> totals(blocks);
    run_totals<<<blocks, superblock>>>(counts.get(), chunk.runs, totals.get());
    cuda_check(cudaGetLastError());
    chunk.totals.resize(blocks);
    totals.download(chunk.totals.data(), blocks);

    const uint64_t mask = (1ull << position.bits) - 1;
    chunk.cells = encode_stream<uint64_t>(CellDelta<Key>{keys.Alternate(), chunk.runs, mask});
    chunk.counts = encode_stream<uint32_t>(CountMinusOne{counts.get(), chunk.runs});

    if (chunk.scheme == Scheme::Multiset) {
        if (velocity.key_bits <= 32)
            encode_multiset<Key, uint32_t>(chunk, keys.Current());
        else
            encode_multiset<Key, uint64_t>(chunk, keys.Current());
    } else if (chunk.scheme == Scheme::Lorenzo) {
        encode_lorenzo(chunk, input.group(3), rows.Current());
    }
    if (has_exceptions)
        chunk.exceptions = encode_exceptions(input, exception_masks.get(), rows.Current(), n);
    return chunk;
}

__global__ void __launch_bounds__(superblock)
decode_positions(StreamView cells, StreamView counts, const uint64_t *particle_offsets,
                 uint32_t runs, PositionParams params, Axes<float> xyz, uint32_t *run_starts,
                 uint32_t *error) {
    __shared__ GolombShared shared;
    using Scan = cub::BlockScan<unsigned long long, superblock>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ uint32_t ends[superblock];
    __shared__ uint64_t keys[superblock];

    const uint32_t sb = blockIdx.x;
    const uint32_t valid_runs = min(uint32_t(superblock), runs - sb * superblock);
    const bool valid = threadIdx.x < valid_runs;
    const uint64_t base = particle_offsets[sb];
    const uint32_t expected = particle_offsets[sb + 1] - base;
    const uint64_t mask = (1ull << params.bits) - 1;
    uint64_t delta;
    uint32_t count;
    if (!decode_block(cells, shared, delta) || !decode_block(counts, shared, count) ||
        __syncthreads_or(valid && (count >= expected || delta > mask))) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }

    unsigned long long key, end, total;
    Scan(scan).InclusiveSum(delta + (threadIdx.x != 0), key);
    __syncthreads();
    Scan(scan).InclusiveSum(valid ? uint64_t(count) + 1 : 0, end, total);
    key &= mask;
    bool invalid_cell = false;
    for (int axis = 0; axis < 3; ++axis) {
        const uint32_t cell = compact_bits(key >> axis);
        invalid_cell |= cell > params.cmax[axis] || !isfinite(reconstruct_position(cell, params, axis));
    }
    if (__syncthreads_or(valid && invalid_cell) || total != expected) {
        if (threadIdx.x == 0)
            atomicExch(error, 1u);
        return;
    }
    ends[threadIdx.x] = end;
    keys[threadIdx.x] = key;
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < expected; i += superblock) {
        int lo = 0;
        int hi = valid_runs - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (ends[mid] > i)
                hi = mid;
            else
                lo = mid + 1;
        }
        const uint64_t row = base + i;
        for (int axis = 0; axis < 3; ++axis)
            xyz.data[axis][row] = reconstruct_position(compact_bits(keys[lo] >> axis), params, axis);
        if (run_starts && i == (lo ? ends[lo - 1] : 0))
            atomicOr(run_starts + row / 32, 1u << (row & 31));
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

template<class Key>
void verify_chunk(const Chunk &chunk, Channels<const float> original, Channels<float> output) {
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
    sort_pairs(keys, rows, chunk.n, position.bits + velocity.key_bits);

    cuda_check(cudaMemset(first_bad.get(), 0xff, sizeof(uint32_t)));
    verify_rows<<<grid_size(chunk.n), threads>>>(original, output, chunk.n, rows.Current(),
                                                 position, velocity, first_bad.get());
    cuda_check(cudaGetLastError());
    uint32_t failure;
    first_bad.download(&failure, 1);
    if (failure != UINT32_MAX) {
        const char *names[] = {"x", "y", "z", "vx", "vy", "vz"};
        throw std::runtime_error("Verification failed at chunk row " + std::to_string(failure / 6) +
                                 " in field " + names[failure % 6]);
    }
}

void decode_chunk(const Chunk &chunk, Channels<float> output, bool on_device,
                  const Channels<const float> *original) {
    const bool multiset = chunk.scheme == Scheme::Multiset;
    const int channels = chunk.scheme == Scheme::Position ? 3 : 6;
    DeviceBuffer<uint32_t> flags(multiset ? (chunk.n + 31) / 32 : 0);
    if (multiset)
        cuda_check(cudaMemset(flags.get(), 0, size_t((chunk.n + 31) / 32) * sizeof(uint32_t)));

    const auto particle_offsets = offsets(chunk.totals);
    DeviceBuffer<uint64_t> particle_starts(particle_offsets.size());
    particle_starts.upload(particle_offsets.data(), particle_offsets.size());
    DeviceBuffer<float> device_output(on_device ? 0 : size_t(chunk.n) * channels);
    Channels<float> decoded = output;
    if (!on_device) {
        for (int axis = 0; axis < channels; ++axis)
            decoded.data[axis] = device_output.get() + size_t(chunk.n) * axis;
    }
    DeviceBuffer<uint32_t> error(1);
    cuda_check(cudaMemset(error.get(), 0, sizeof(uint32_t)));
    {
        const UploadedStream cells(chunk.cells), counts(chunk.counts);
        decode_positions<<<chunk.totals.size(), superblock>>>(cells.view(), counts.view(), particle_starts.get(),
                                                              chunk.runs, chunk.position, decoded.group(0),
                                                              flags.get(), error.get());
        cuda_check(cudaGetLastError());
        check_decode_error(error, "Invalid HPZ file: malformed position stream");
    }
    if (multiset) {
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
        apply_exceptions<<<grid_size(count), threads>>>(exceptions.get(), count, decoded);
        cuda_check(cudaGetLastError());
        cuda_check(cudaStreamSynchronize(nullptr));
    }

    if (original) {
        if (chunk.position.bits + chunk.velocity.key_bits <= 32)
            verify_chunk<uint32_t>(chunk, *original, decoded);
        else
            verify_chunk<uint64_t>(chunk, *original, decoded);
    }

    if (!on_device) {
        for (int axis = 0; axis < channels; ++axis) {
            cuda_check(cudaMemcpy(output.data[axis], decoded.data[axis], size_t(chunk.n) * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }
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

void decompress_all(const uint8_t *buf, size_t len, float *out[6], bool on_device,
                    const Fields *original) {
    const Directory directory = read_directory(buf, len);
    if (original && original->n != directory.particles)
        throw std::invalid_argument("Original particle count differs from the HPZ file");
    if (!directory.particles)
        return;
    if (directory.particles > SIZE_MAX / sizeof(float))
        throw std::invalid_argument("Particle count exceeds the supported output size");
    const int channels = directory.positions_only ? 3 : 6;
    if (original)
        validate_inputs(*original, channels);

    size_t offset = 0;
    for (const ChunkEntry &entry : directory.chunks) {
        const auto chunk = read_chunk(buf, entry, directory.positions_only);
        const Channels<float> output = output_channels(out, channels, offset);
        if (original) {
            const InputChunk input(*original, offset, chunk.n, channels);
            const auto view = input.view();
            decode_chunk(chunk, output, on_device, &view);
        } else {
            decode_chunk(chunk, output, on_device, nullptr);
        }
        offset += entry.n;
    }
}

} // namespace
} // namespace hpz::detail

namespace hpz {

std::vector<uint8_t> compress(const Fields &fields, const Options &options) {
    using namespace detail;
    if (options.mode != Mode::High || options.store_order)
        throw std::invalid_argument("HPZ currently supports HIGH compression in codec order");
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

    Extent domain;
    if (options.domain)
        apply_domain(domain, *options.domain);
    auto file = begin_file(options, fields.n, static_cast<uint32_t>(chunks));
    if (!fields.n)
        return file;
    const int channels = options.positions_only ? 3 : 6;
    validate_inputs(fields, channels);

    const DeviceGuard device(options.device);
    const bool skip_positions = options.domain && options.eb_mode == EbMode::Abs;
    const Extent measured = measure_extent(fields, options.chunk, skip_positions ? 3 : 0, channels);
    Extent grid = measured;
    if (options.domain) {
        std::copy_n(domain.lo, 3, grid.lo);
        std::copy_n(domain.hi, 3, grid.hi);
    }
    const auto pos_bounds = field_bounds(measured, 0, options.eb_mode, options.eps_pos);
    const PositionParams position = make_position_params(grid, pos_bounds);
    VelocityParams velocity;
    if (!options.positions_only) {
        const auto vel_bounds = field_bounds(measured, 3, options.eb_mode, options.eps_vel);
        velocity = make_velocity_params(measured, vel_bounds, position.bits);
    }

    for (uint32_t i = 0; i < chunks; ++i) {
        const uint64_t offset = uint64_t(i) * options.chunk;
        const uint32_t n = std::min<uint64_t>(options.chunk, fields.n - offset);
        const InputChunk input(fields, offset, n, channels);
        const Chunk chunk = position.bits + velocity.key_bits <= 32 ?
            encode_chunk<uint32_t>(input.view(), n, grid, position, velocity) :
            encode_chunk<uint64_t>(input.view(), n, grid, position, velocity);
        append_chunk(file, i, chunk);
    }
    return file;
}

void decompress(const uint8_t *buf, size_t len, float *out[6], bool out_on_device) {
    detail::decompress_all(buf, len, out, out_on_device, nullptr);
}

size_t decompress_chunk(const uint8_t *buf, size_t len, uint32_t index, float *out[6]) {
    using namespace detail;
    const Directory directory = read_directory(buf, len);
    if (index >= directory.chunks.size())
        throw std::out_of_range("Chunk index is outside the HPZ file");
    const auto chunk = read_chunk(buf, directory.chunks[index], directory.positions_only);
    const int channels = directory.positions_only ? 3 : 6;
    decode_chunk(chunk, output_channels(out, channels, 0), false, nullptr);
    return chunk.n;
}

void decompress_verified(const uint8_t *buf, size_t len, const Fields &original, float *out[6]) {
    detail::decompress_all(buf, len, out, false, &original);
}

} // namespace hpz
