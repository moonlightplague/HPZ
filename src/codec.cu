#include "cuda_util.cuh"
#include "golomb.cuh"
#include "morton.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace hpz::detail {
namespace {

constexpr int threads = 256;

template<class T>
struct Axes {
    T *data[3];
};

struct Extent {
    float lo[3], hi[3];
};

class InputChunk {
public:
    InputChunk(const Fields &fields, uint64_t offset, uint32_t count)
        : bytes_(fields.on_device ? 0 : size_t(count) * 3) {
        const float *input[] = {fields.x, fields.y, fields.z};
        for (int axis = 0; axis < 3; ++axis) {
            const float *source = input[axis] + offset;
            if (fields.on_device) {
                axes.data[axis] = source;
            } else {
                float *dest = bytes_.get() + size_t(count) * axis;
                cuda_check(cudaMemcpy(dest, source, size_t(count) * sizeof(float), cudaMemcpyHostToDevice));
                axes.data[axis] = dest;
            }
        }
    }

    Axes<const float> axes;

private:
    DeviceBuffer<float> bytes_;
};

int grid_size(uint32_t n) {
    return std::min<uint32_t>((n + threads - 1) / threads, 2048);
}

__device__ uint32_t ordered_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

float ordered_float(uint32_t ordered) {
    const uint32_t bits = ordered & 0x80000000u ? ordered & 0x7fffffffu : ~ordered;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

__global__ void range_kernel(Axes<const float> xyz, uint32_t n, uint32_t *range) {
    using Reduce = cub::BlockReduce<uint32_t, threads>;
    __shared__ typename Reduce::TempStorage storage;
    for (int axis = 0; axis < 3; ++axis) {
        uint32_t lo = UINT32_MAX;
        uint32_t hi = 0;
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
            const uint32_t ordered = ordered_bits(xyz.data[axis][i]);
            lo = min(lo, ordered);
            hi = max(hi, ordered);
        }
        const uint32_t block_lo = Reduce(storage).Reduce(lo, cub::Min());
        __syncthreads();
        const uint32_t block_hi = Reduce(storage).Reduce(hi, cub::Max());
        if (threadIdx.x == 0) {
            atomicMin(range + 2 * axis, block_lo);
            atomicMax(range + 2 * axis + 1, block_hi);
        }
        __syncthreads();
    }
}

Extent measure_extent(const Fields &fields, uint32_t chunk_size) {
    uint32_t range[6] = {UINT32_MAX, 0, UINT32_MAX, 0, UINT32_MAX, 0};
    DeviceBuffer<uint32_t> device_range(6);
    device_range.upload(range, 6);
    for (uint64_t offset = 0; offset < fields.n; offset += chunk_size) {
        const uint32_t n = std::min<uint64_t>(fields.n - offset, chunk_size);
        const InputChunk input(fields, offset, n);
        range_kernel<<<grid_size(n), threads>>>(input.axes, n, device_range.get());
        cuda_check(cudaGetLastError());
    }
    device_range.download(range, 6);
    Extent extent;
    for (int axis = 0; axis < 3; ++axis) {
        extent.lo[axis] = ordered_float(range[2 * axis]);
        extent.hi[axis] = ordered_float(range[2 * axis + 1]);
        if (!std::isfinite(extent.lo[axis]) || !std::isfinite(extent.hi[axis]))
            throw std::invalid_argument("Position fields must contain finite values");
    }
    return extent;
}

Extent domain_extent(const std::array<double, 6> &domain) {
    Extent extent;
    for (int axis = 0; axis < 3; ++axis) {
        extent.lo[axis] = static_cast<float>(domain[2 * axis]);
        extent.hi[axis] = static_cast<float>(domain[2 * axis + 1]);
        if (!std::isfinite(extent.lo[axis]) || !std::isfinite(extent.hi[axis]) ||
            domain[2 * axis] > domain[2 * axis + 1])
            throw std::invalid_argument("Domain requires three finite, ordered float32 intervals");
    }
    return extent;
}

PositionParams make_params(const Extent &grid, const Extent &data, const Options &options) {
    PositionParams params;
    double ranges[3];
    for (int axis = 0; axis < 3; ++axis)
        ranges[axis] = double(data.hi[axis]) - data.lo[axis];
    const double min_range = std::min({ranges[0], ranges[1], ranges[2]});

    for (int axis = 0; axis < 3; ++axis) {
        const double span = double(grid.hi[axis]) - grid.lo[axis];
        const double range = options.eb_mode == EbMode::RelMin ? min_range : ranges[axis];
        const double bound = options.eb_mode == EbMode::Abs ? options.eps_pos : options.eps_pos * range;
        if (!std::isfinite(bound))
            throw std::invalid_argument("Position error bound overflow");

        params.lo[axis] = grid.lo[axis];
        const double max_float = std::numeric_limits<float>::max();
        float rounded = static_cast<float>(std::min(bound, max_float));
        if (double(rounded) > bound)
            rounded = std::nextafter(rounded, 0.0f);
        params.bound[axis] = rounded;

        const double magnitude = std::max(std::abs(double(grid.lo[axis])), std::abs(double(grid.hi[axis])));
        const double ulp = std::ldexp(1.0, std::ilogb(std::max(magnitude, 1e-30)) - 23);
        const double margin = bound ? std::max(0x1p-16, 2 * ulp / bound) : 1.0;
        if (margin >= 1.0 && span == 0)
            continue; // An exact, constant axis needs no grid.
        if (margin >= 1.0)
            throw std::invalid_argument("Position error bound is too small for the grid");
        const float step = static_cast<float>(std::min(2.0 * bound * (1.0 - margin), max_float));
        if (!(step > 0))
            throw std::invalid_argument("Position quantization step underflow");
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

__device__ float reconstruct(uint32_t cell, PositionParams params, int axis) {
    return params.step[axis] == 0 ? params.lo[axis] :
           __fmaf_rn(static_cast<float>(cell) + 0.5f, params.step[axis], params.lo[axis]);
}

__device__ bool within_bound(float value, uint32_t cell, PositionParams params, int axis) {
    return fabs(double(value) - reconstruct(cell, params, axis)) <= params.bound[axis];
}

__device__ uint32_t quantize(float value, float domain_hi, PositionParams params, int axis,
                             bool &valid) {
    if (!isfinite(value) || value < params.lo[axis] || value > domain_hi) {
        valid = false;
        return 0;
    }
    if (params.step[axis] == 0)
        return 0;

    const float relative = value - params.lo[axis];
    const float position = isfinite(relative) && isfinite(params.inv[axis]) ?
        __fmaf_rn(relative, params.inv[axis], 0.0f) :
        static_cast<float>((double(value) - params.lo[axis]) / params.step[axis]);
    const uint32_t cell = __float2uint_rd(fminf(position, float(params.cmax[axis])));
    if (within_bound(value, cell, params, axis))
        return cell;
    if (cell > 0 && within_bound(value, cell - 1, params, axis))
        return cell - 1;
    if (cell < params.cmax[axis] && within_bound(value, cell + 1, params, axis))
        return cell + 1;
    valid = false;
    return cell;
}

template<class Key>
__global__ void quantize_kernel(Axes<const float> xyz, uint32_t n, Extent grid, PositionParams params,
                                Key *keys, uint32_t *bad_input) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        bool valid = true;
        uint32_t cell[3];
        for (int axis = 0; axis < 3; ++axis)
            cell[axis] = quantize(xyz.data[axis][i], grid.hi[axis], params, axis, valid);
        if (!valid)
            atomicExch(bad_input, 1u);
        keys[i] = morton(cell[0], cell[1], cell[2]);
    }
}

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

struct WordCount {
    __host__ __device__ uint64_t operator()(uint32_t count) const { return count; }
};

template<class T, class Source>
Stream encode_stream(Source source) {
    const uint32_t blocks = superblocks(source.count);
    Stream stream;
    stream.codes.resize(size_t(blocks) * codes_per_superblock);
    stream.sizes.resize(blocks);
    DeviceBuffer<uint8_t> codes(stream.codes.size());
    DeviceBuffer<uint32_t> sizes(blocks + 1);
    DeviceBuffer<uint64_t> offsets(blocks + 1);

    plan_stream<T><<<blocks, superblock>>>(source, codes.get(), sizes.get());
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemset(sizes.get() + blocks, 0, sizeof(uint32_t)));
    auto word_counts = thrust::make_transform_iterator(sizes.get(), WordCount{});
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, word_counts, offsets.get(), blocks + 1);
    });

    uint64_t words;
    cuda_check(cudaMemcpy(&words, offsets.get() + blocks, sizeof(words), cudaMemcpyDeviceToHost));
    stream.words.resize(words);
    DeviceBuffer<uint32_t> payload(words);
    write_stream<T><<<blocks, superblock>>>(source, codes.get(), offsets.get(), payload.get());
    cuda_check(cudaGetLastError());
    payload.download(stream.words.data(), words);
    codes.download(stream.codes.data(), stream.codes.size());
    std::vector<uint32_t> word_sizes(blocks);
    sizes.download(word_sizes.data(), blocks);
    std::copy(word_sizes.begin(), word_sizes.end(), stream.sizes.begin());
    return stream;
}

__global__ void run_totals(const uint32_t *counts, uint32_t runs, uint32_t *totals) {
    using Reduce = cub::BlockReduce<uint32_t, superblock>;
    __shared__ typename Reduce::TempStorage storage;
    const uint32_t i = blockIdx.x * superblock + threadIdx.x;
    const uint32_t sum = Reduce(storage).Sum(i < runs ? counts[i] : 0);
    if (threadIdx.x == 0)
        totals[blockIdx.x] = sum;
}

template<class Key>
PositionChunk encode_chunk(Axes<const float> xyz, uint32_t n, Extent grid, PositionParams params) {
    DeviceBuffer<Key> keys_a(n), keys_b(n);
    DeviceBuffer<uint32_t> error(1), device_runs(1);
    cuda_check(cudaMemset(error.get(), 0, sizeof(uint32_t)));
    quantize_kernel<<<grid_size(n), threads>>>(xyz, n, grid, params, keys_a.get(), error.get());
    cuda_check(cudaGetLastError());
    uint32_t bad;
    error.download(&bad, 1);
    if (bad)
        throw std::invalid_argument("A position is nonfinite, outside the domain, or cannot meet the requested bound");

    cub::DoubleBuffer<Key> keys(keys_a.get(), keys_b.get());
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceRadixSort::SortKeys(temp, bytes, keys, n, 0, params.bits);
    });
    DeviceBuffer<uint32_t> counts(n);
    with_cub_storage([&](void *temp, size_t &bytes) {
        return cub::DeviceRunLengthEncode::Encode(temp, bytes, keys.Current(), keys.Alternate(),
                                                  counts.get(), device_runs.get(), n);
    });

    PositionChunk chunk;
    chunk.n = n;
    chunk.params = params;
    device_runs.download(&chunk.runs, 1);

    const uint32_t blocks = superblocks(chunk.runs);
    DeviceBuffer<uint32_t> totals(blocks);
    run_totals<<<blocks, superblock>>>(counts.get(), chunk.runs, totals.get());
    cuda_check(cudaGetLastError());
    chunk.totals.resize(blocks);
    totals.download(chunk.totals.data(), blocks);

    const uint64_t mask = (1ull << params.bits) - 1;
    chunk.cells = encode_stream<uint64_t>(CellDelta<Key>{keys.Alternate(), chunk.runs, mask});
    chunk.counts = encode_stream<uint32_t>(CountMinusOne{counts.get(), chunk.runs});
    return chunk;
}

template<class T>
std::vector<uint64_t> offsets(const std::vector<T> &sizes) {
    std::vector<uint64_t> result(sizes.size() + 1);
    for (size_t i = 0; i < sizes.size(); ++i)
        result[i + 1] = result[i] + sizes[i];
    return result;
}

class UploadedStream {
public:
    explicit UploadedStream(const Stream &stream)
        : codes_(stream.codes.size()), offsets_(stream.sizes.size() + 1), words_(stream.words.size()) {
        const auto word_offsets = offsets(stream.sizes);
        codes_.upload(stream.codes.data(), stream.codes.size());
        offsets_.upload(word_offsets.data(), word_offsets.size());
        words_.upload(stream.words.data(), stream.words.size());
    }

    StreamView view() const { return {codes_.get(), offsets_.get(), words_.get()}; }

private:
    DeviceBuffer<uint8_t> codes_;
    DeviceBuffer<uint64_t> offsets_;
    DeviceBuffer<uint32_t> words_;
};

__global__ void __launch_bounds__(superblock)
decode_positions(StreamView cells, StreamView counts, const uint64_t *particle_offsets,
                 uint32_t runs, PositionParams params, Axes<float> xyz, uint32_t *error) {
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
        invalid_cell |= cell > params.cmax[axis] || !isfinite(reconstruct(cell, params, axis));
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
        for (int axis = 0; axis < 3; ++axis)
            xyz.data[axis][base + i] = reconstruct(compact_bits(keys[lo] >> axis), params, axis);
    }
}

void decode_chunk(const PositionChunk &chunk, float *out[6], bool on_device) {
    const UploadedStream cells(chunk.cells), counts(chunk.counts);
    const auto particle_offsets = offsets(chunk.totals);
    DeviceBuffer<uint64_t> particle_starts(particle_offsets.size());
    particle_starts.upload(particle_offsets.data(), particle_offsets.size());
    DeviceBuffer<float> device_output(on_device ? 0 : size_t(chunk.n) * 3);
    Axes<float> xyz;
    for (int axis = 0; axis < 3; ++axis)
        xyz.data[axis] = on_device ? out[axis] : device_output.get() + size_t(chunk.n) * axis;
    DeviceBuffer<uint32_t> error(1);
    cuda_check(cudaMemset(error.get(), 0, sizeof(uint32_t)));
    decode_positions<<<chunk.totals.size(), superblock>>>(cells.view(), counts.view(), particle_starts.get(),
                                                          chunk.runs, chunk.params, xyz, error.get());
    cuda_check(cudaGetLastError());
    uint32_t bad;
    error.download(&bad, 1);
    if (bad)
        throw std::runtime_error("Invalid HPZ file: malformed position stream");

    if (!on_device) {
        for (int axis = 0; axis < 3; ++axis)
            cuda_check(cudaMemcpy(out[axis], xyz.data[axis], size_t(chunk.n) * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

void validate_outputs(float *out[6]) {
    if (!out || !out[0] || !out[1] || !out[2])
        throw std::invalid_argument("Three position output arrays are required");
}

} // namespace
} // namespace hpz::detail

namespace hpz {

std::vector<uint8_t> compress(const Fields &fields, const Options &options) {
    using namespace detail;
    if (!options.positions_only || options.mode != Mode::High || options.store_order)
        throw std::invalid_argument("M1 supports positions-only HIGH compression");
    if (options.eb_mode != EbMode::Abs && options.eb_mode != EbMode::Rel && options.eb_mode != EbMode::RelMin)
        throw std::invalid_argument("Unknown error-bound mode");
    if (!std::isfinite(options.eps_pos) || options.eps_pos < 0)
        throw std::invalid_argument("Position error bound must be finite and nonnegative");
    if (options.chunk < min_chunk || options.chunk > max_chunk)
        throw std::invalid_argument("Chunk size must be in [1048576, 268435456]");
    const uint64_t chunks = fields.n / options.chunk + (fields.n % options.chunk != 0);
    if (chunks > UINT32_MAX || fields.n > SIZE_MAX / sizeof(float))
        throw std::invalid_argument("Particle count exceeds the supported range");

    const auto domain = options.domain ? std::optional<Extent>(domain_extent(*options.domain)) : std::nullopt;
    auto file = begin_file(options, fields.n, static_cast<uint32_t>(chunks));
    if (!fields.n)
        return file;
    if (!fields.x || !fields.y || !fields.z)
        throw std::invalid_argument("Three position input arrays are required");

    const DeviceGuard device(options.device);
    const Extent measured = domain && options.eb_mode == EbMode::Abs ? *domain : measure_extent(fields, options.chunk);
    const Extent grid = domain.value_or(measured);
    const PositionParams params = make_params(grid, measured, options);
    for (uint32_t i = 0; i < chunks; ++i) {
        const uint64_t offset = uint64_t(i) * options.chunk;
        const uint32_t n = std::min<uint64_t>(options.chunk, fields.n - offset);
        const InputChunk input(fields, offset, n);
        const PositionChunk chunk = params.bits <= 32 ?
            encode_chunk<uint32_t>(input.axes, n, grid, params) :
            encode_chunk<uint64_t>(input.axes, n, grid, params);
        append_chunk(file, i, chunk);
    }
    return file;
}

void decompress(const uint8_t *buf, size_t len, float *out[6], bool out_on_device) {
    using namespace detail;
    const Directory directory = read_directory(buf, len);
    if (!directory.particles)
        return;
    if (directory.particles > SIZE_MAX / sizeof(float))
        throw std::invalid_argument("Particle count exceeds the supported output size");
    validate_outputs(out);
    size_t offset = 0;
    for (const ChunkEntry &entry : directory.chunks) {
        const auto chunk = read_chunk(buf, entry);
        float *xyz[6] = {out[0] + offset, out[1] + offset, out[2] + offset};
        decode_chunk(chunk, xyz, out_on_device);
        offset += entry.n;
    }
}

size_t decompress_chunk(const uint8_t *buf, size_t len, uint32_t index, float *out[6]) {
    using namespace detail;
    const Directory directory = read_directory(buf, len);
    if (index >= directory.chunks.size())
        throw std::out_of_range("Chunk index is outside the HPZ file");
    validate_outputs(out);
    const auto chunk = read_chunk(buf, directory.chunks[index]);
    decode_chunk(chunk, out, false);
    return chunk.n;
}

} // namespace hpz
