#include "fast_tiles.cuh"

#include "../extent.hpp"

namespace hpz::hpg_detail {
constexpr int position_decode_threads = 256;
constexpr int position_decode_items = superblock / position_decode_threads;

__device__ __forceinline__ void decode_positions_body(StreamView cells, StreamView counts, const uint64_t *particle_offsets,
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
                const uint32_t cell = ::hpz::detail::compact_bits(cell_key >> axis);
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

} // namespace hpz::hpg_detail

#include "gpu_encode.cuh"
#include "gpu_decode.cuh"

namespace hpz::gpu {
namespace {
using namespace hpz::hpg_detail;
using namespace hpz::hpg_detail::resident;

void validate(Shape shape) {
    if (!shape.n || (shape.fields != 3 && shape.fields != 6) ||
        shape.chunk < tile || shape.chunk > max_chunk || shape.chunk % tile != 0)
        throw std::invalid_argument("Expected n>0, 3 or 6 fields, chunk a multiple of 4096 up to 2^28");
    if (shape.n > (SIZE_MAX - sizeof(Header)) / 128)
        throw std::overflow_error("HPG1 size overflow");
}

void check_buffers(const uint8_t *data, size_t cap, Result *out) {
    if (!data || uintptr_t(data)%8 || !out || uintptr_t(out)%alignof(Result) || cap < sizeof(Header))
        throw std::invalid_argument("Missing, undersized or unaligned HPG1 buffers");
}

template<bool Six>
void set_shared_limit() {
    constexpr size_t shared = sizeof(typename Sort<Six>::Scratch);
    if constexpr (shared > 48 * 1024)
        cuda_check(cudaFuncSetAttribute(encode_spatial<Six>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
}

template<int Fields>
void reduce_range(Channels<const float> in, uint32_t n, State *s, cudaStream_t st) {
    bool aligned = true;
    for (int i = 0; i < Fields; ++i) aligned &= uintptr_t(in.data[i]) % 16 == 0;
    if (aligned)
        range_kernel<0,Fields,true><<<grid_size((n+3)/4),threads,0,st>>>(in,n,s->range);
    else
        range_kernel<0,Fields,false><<<grid_size(n),threads,0,st>>>(in,n,s->range);
}

template<class F>
void chunks(Shape shape, F f) {
    for (uint64_t offset = 0; offset < shape.n; offset += shape.chunk)
        f(offset, uint32_t(std::min<uint64_t>(shape.chunk, shape.n-offset)));
}
} // namespace

size_t capacity(Shape shape) {
    validate(shape);
    // Per 1024 particles, at most 64+12 position bits, 3*32 residual
    // bits and 64 gap bits per particle, plus selectors, lengths and
    // padding. Token is only chosen when smaller than Golomb.
    const size_t slots = (shape.n + 1023) / 1024;
    const size_t records = (shape.n + shape.chunk - 1) / shape.chunk;
    const size_t payload = shape.fields == 6 ? 32*1024 : 10*1024;
    return sizeof(Header) + records*(sizeof(Record)+8) + slots*payload
         + shape.n*shape.fields*sizeof(Patch);
}

void compress_async(const Fields &input, Shape shape, double relative_error,
                    uint8_t *archive, size_t cap, Result *result, cudaStream_t stream, Entropy entropy) {
    validate(shape);
    check_buffers(archive,cap,result);
    if (input.n != shape.n || !std::isfinite(relative_error) || relative_error <= 0 ||
        (entropy != Entropy::Token && entropy != Entropy::Golomb))
        throw std::invalid_argument("Invalid HPG1 input size, entropy mode or relative error");
    const float *fields[] = {input.x,input.y,input.z,input.vx,input.vy,input.vz};
    for (unsigned j = 0; j < shape.fields; ++j)
        if (!fields[j]) throw std::invalid_argument("Missing GPU input field");
    if (shape.fields == 6) set_shared_limit<true>();
    else set_shared_limit<false>();
    Temp<State> state(1,stream);
    cuda_check(cudaMemsetAsync(state.p,0,sizeof(State),stream));
    cuda_check(cudaMemsetAsync(result,0,sizeof(Result),stream));
    cuda_check(cudaMemsetAsync(archive,0,sizeof(Header),stream));
    auto *header = reinterpret_cast<Header *>(archive);
    auto input_at = [&](uint64_t offset) {
        Channels<const float> in{};
        for (unsigned j = 0; j < shape.fields; ++j) in.data[j] = fields[j] + offset;
        return in;
    };
    chunks(shape, [&](uint64_t offset, uint32_t n) {
        if (shape.fields == 6) reduce_range<6>(input_at(offset), n, state.p, stream);
        else reduce_range<3>(input_at(offset), n, state.p, stream);
    });
    start_encode<<<1,1,0,stream>>>(state.p,header,shape,relative_error,result);
    chunks(shape, [&](uint64_t offset, uint32_t n) {
        if (shape.fields == 6)
            encode_one<true>(state.p,input_at(offset),n,archive,cap,entropy==Entropy::Token,result,stream);
        else
            encode_one<false>(state.p,input_at(offset),n,archive,cap,false,result,stream);
    });
    commit<<<1,1,0,stream>>>(header,state.p,result);
    cuda_check(cudaGetLastError());
}

void decompress_async(const uint8_t *archive, size_t cap, Shape shape, float *const output[],
                      Result *result, cudaStream_t stream) {
    validate(shape);
    check_buffers(archive,cap,result);
    for (unsigned j = 0; j < shape.fields; ++j)
        if (!output || !output[j]) throw std::invalid_argument("Missing GPU output field");
    Temp<State> state(1,stream);
    cuda_check(cudaMemsetAsync(state.p,0,sizeof(State),stream));
    cuda_check(cudaMemsetAsync(result,0,sizeof(Result),stream));
    const auto *header = reinterpret_cast<const Header *>(archive);
    open_file<<<1,1,0,stream>>>(header,cap,shape,state.p,result);
    chunks(shape, [&](uint64_t offset, uint32_t n) {
        Channels<float> dst{};
        for (unsigned j = 0; j < shape.fields; ++j) dst.data[j] = output[j] + offset;
        decode_one(state.p,archive,n,shape.fields,dst,result,stream);
    });
    finish_decode<<<1,1,0,stream>>>(header,state.p,result);
    cuda_check(cudaGetLastError());
}
namespace {

constexpr size_t workspace_base = 8u << 20;
constexpr size_t workspace_per_row = 96; // Budget estimate. Retry allocation failures.

template<class T>
struct HostBuffer {
    T *data{};
    explicit HostBuffer(size_t count) {
        if (count)
            cuda_check(cudaMalloc(&data, count * sizeof(T)));
    }
    ~HostBuffer() {
        if (data)
            cudaFree(data);
    }
    HostBuffer(const HostBuffer &) = delete;
    HostBuffer &operator=(const HostBuffer &) = delete;
};

__global__ void seed_extrema(State *state, Extent extent, uint32_t fields) {
    for (uint32_t axis = 0; axis < fields; ++axis) {
        state->range[2 * axis] = ~ordered_bits(extent.lo[axis]);
        state->range[2 * axis + 1] = ordered_bits(extent.hi[axis]);
    }
}

__global__ void reset_record(Result *result) {
    *result = {sizeof(Header), success, 0};
}

__global__ void finish_host_archive(Header *header, uint64_t bytes) {
    header->bytes = bytes;
}

void check_encoded(cudaStream_t stream, const Result *device, Result &host) {
    cuda_check(cudaMemcpyAsync(&host, device, sizeof(host), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    switch (host.status) {
    case success: return;
    case invalid_input: throw std::invalid_argument("HPG1 input contains invalid particle data");
    case unsupported_grid: throw std::invalid_argument("HPG1 quantization grid exceeds supported limits");
    case insufficient_space: throw std::length_error("HPG1 output exceeds its allocated capacity");
    default: throw std::runtime_error("Unexpected HPG1 encoding status");
    }
}

Channels<const float> stage_columns(const Fields &input, uint64_t offset, size_t n,
                                    uint32_t fields, float *storage, size_t stride,
                                    cudaStream_t stream) {
    const float *columns[] = {input.x, input.y, input.z, input.vx, input.vy, input.vz};
    Channels<const float> staged{};
    for (uint32_t axis = 0; axis < fields; ++axis) {
        auto *target = storage + axis * stride;
        cuda_check(cudaMemcpyAsync(target, columns[axis] + offset, n * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        staged.data[axis] = target;
    }
    return staged;
}

HostArchive encode_staged(const Fields &input, Shape shape, double rel, Entropy entropy) {
    detail::ExecutionStream execution;
    const auto stream = execution.get();
    const size_t stride = (shape.n + 3) & ~size_t(3);
    const size_t cap = capacity(shape);
    HostBuffer<float> storage(stride * shape.fields);
    HostBuffer<uint8_t> archive(cap);
    HostBuffer<Result> result(1);
    const auto p = stage_columns(input, 0, shape.n, shape.fields, storage.data, stride, stream);
    const Fields device{p.data[0], p.data[1], p.data[2], p.data[3], p.data[4], p.data[5], shape.n, true};
    compress_async(device, shape, rel, archive.data, cap, result.data, stream, entropy);
    Result size;
    check_encoded(stream, result.data, size);
    HostArchive out{std::vector<uint8_t>(size.bytes), shape, false};
    cuda_check(cudaMemcpyAsync(out.bytes.data(), archive.data, size.bytes, cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    return out;
}

HostArchive encode_streamed(const Fields &input, Shape shape, double rel, Extent extrema, Entropy entropy) {
    detail::ExecutionStream execution;
    const auto stream = execution.get();
    const size_t stride = (std::min<uint64_t>(shape.n, shape.chunk) + 3) & ~size_t(3);
    const size_t cap = capacity({std::min<uint64_t>(shape.n, shape.chunk), shape.fields, shape.chunk});
    HostBuffer<float> storage(stride * shape.fields);
    HostBuffer<uint8_t> archive(cap);
    HostBuffer<State> state(1);
    HostBuffer<Result> result(1);
    auto *header = reinterpret_cast<Header *>(archive.data);
    if (shape.fields == 6) set_shared_limit<true>();
    else set_shared_limit<false>();
    cuda_check(cudaMemsetAsync(state.data, 0, sizeof(State), stream));
    cuda_check(cudaMemsetAsync(result.data, 0, sizeof(Result), stream));
    cuda_check(cudaMemsetAsync(header, 0, sizeof(Header), stream));
    seed_extrema<<<1, 1, 0, stream>>>(state.data, extrema, shape.fields);
    start_encode<<<1, 1, 0, stream>>>(state.data, header, shape, rel, result.data);
    HostArchive out{std::vector<uint8_t>(sizeof(Header)), shape, true};
    chunks(shape, [&](uint64_t offset, uint32_t n) {
        if (offset)
            reset_record<<<1, 1, 0, stream>>>(result.data);
        const auto staged = stage_columns(input, offset, n, shape.fields, storage.data, stride, stream);
        if (shape.fields == 6)
            encode_one<true>(state.data, staged, n, archive.data, cap, entropy == Entropy::Token, result.data, stream);
        else
            encode_one<false>(state.data, staged, n, archive.data, cap, false, result.data, stream);
        commit<<<1, 1, 0, stream>>>(header, state.data, result.data);
        cuda_check(cudaGetLastError());
        Result size;
        check_encoded(stream, result.data, size);
        const size_t bytes = size.bytes - sizeof(Header);
        const size_t start = out.bytes.size();
        if (bytes > out.bytes.max_size() - start)
            throw std::length_error("HPG1 archive is too large");
        out.bytes.resize(start + bytes);
        cuda_check(cudaMemcpyAsync(out.bytes.data() + start, archive.data + sizeof(Header), bytes,
                                   cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
    });
    finish_host_archive<<<1, 1, 0, stream>>>(header, out.bytes.size());
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpyAsync(out.bytes.data(), header, sizeof(Header), cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaStreamSynchronize(stream));
    return out;
}

bool fits(Shape shape, size_t rows, size_t budget) {
    const size_t active = std::min<size_t>(rows, shape.chunk);
    const size_t archive = capacity({rows, shape.fields, shape.chunk});
    const size_t estimated = workspace_base + active * workspace_per_row + archive +
                             ((rows + 3) & ~size_t(3)) * shape.fields * sizeof(float);
    return estimated <= budget;
}

} // namespace

HostArchive compress_host(const Fields &input, Shape shape, double relative_error,
                          int device, Entropy entropy, size_t device_budget) {
    validate(shape);
    if (input.n != shape.n || input.on_device || !std::isfinite(relative_error) || relative_error <= 0 ||
        (entropy != Entropy::Token && entropy != Entropy::Golomb))
        throw std::invalid_argument("Invalid HPG1 host input or relative error");
    const float *columns[] = {input.x, input.y, input.z, input.vx, input.vy, input.vz};
    for (uint32_t axis = 0; axis < shape.fields; ++axis)
        if (!columns[axis])
            throw std::invalid_argument("Missing HPG1 host field");

    const detail::DeviceGuard guard(device);
    size_t free_bytes, total_bytes;
    cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes));
    const size_t budget = std::min(free_bytes, device_budget);
    if (fits(shape, shape.n, budget)) {
        try {
            return encode_staged(input, shape, relative_error, entropy);
        } catch (const CudaError &error) {
            if (error.code != cudaErrorMemoryAllocation)
                throw;
            cudaGetLastError();
        }
    }

    while (!fits(shape, std::min<uint64_t>(shape.n, shape.chunk), budget)) {
        if (shape.chunk == tile)
            throw std::length_error("HPG1 memory budget is too small for a single tile");
        shape.chunk = std::max(tile, (shape.chunk / 2 / tile) * tile);
    }
    const auto extrema = detail::measure_host_extent(input, 0, shape.fields);
    for (;;) {
        try {
            return encode_streamed(input, shape, relative_error, extrema, entropy);
        } catch (const CudaError &error) {
            if (error.code != cudaErrorMemoryAllocation || shape.chunk == tile)
                throw;
            cudaGetLastError();
            shape.chunk = std::max(tile, (shape.chunk / 2 / tile) * tile);
        }
    }
}

} // namespace hpz::gpu
