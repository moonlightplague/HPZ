#pragma once

namespace hpz::detail {

// Fixed scratch slots let each CTA plan and write its slice without waiting
// for a global scan. Raw coding bounds a zigzag delta of two int16s at 17 bits.
constexpr uint32_t residual_stride = 17 * codes_per_superblock;

struct VelocitySlots {
    uint8_t *codes;
    uint32_t *words;
    SliceLayout *layouts;
    uint32_t stride;

    __device__ uint8_t *selectors(uint32_t slot, int axis) const {
        return codes + slot * velocity_plan_codes + axis * codes_per_superblock;
    }
    __device__ uint32_t *payload(uint32_t slot, int axis) const {
        return words + size_t(slot) * stride + axis * residual_stride;
    }
};

__global__ void __launch_bounds__(slice_threads, 3)
encode_multiset_slots(const uint64_t *keys, uint32_t n, VelocityParams params, VelocitySlots out) {
    __shared__ VelocityPlanScratch<uint32_t> scratch;
    __shared__ uint8_t codes[velocity_plan_codes];
    __shared__ SliceLayout layout;
    __shared__ uint32_t words[superblock];
    __shared__ WriteScan<slice_items>::TempStorage scan;
    const uint32_t slot = blockIdx.x, start = slot * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - start);
    plan_velocity_slice(keys + start, valid, params, codes, layout, scratch);
    if (!threadIdx.x)
        out.layouts[slot] = layout;
    for (int a = 0; a < 4; ++a) {
        const auto count = layout.counts.segments;
        const auto *symbols = a == 3 ? scratch.symbols.gaps : scratch.symbols.first[a];
        write_velocity_slice(symbols, a == 3 ? valid - count : count, codes + a * codes_per_superblock,
                             out.selectors(slot, a), 0, out.payload(slot, a), 0, layout.words[a], words, scan);
    }
}

// Skip radix digits that are constant across a tile. Keep the sentinel
// in the comparison for a partial tile so padding remains last.
template<int Threads, int Items, class Scratch>
__device__ void rank_joint(Scratch &tile, uint64_t (&keys)[Items], int first_bit, int bits) {
    const uint32_t first = warp_striped_first<Items>();
    __shared__ uint64_t reference;
    if (!threadIdx.x)
        reference = keys[0];
    __syncthreads();
    uint64_t diff = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        diff |= keys[j] ^ reference;
    for (int bit = first_bit; bit < bits; bit += tile_radix) {
        if (!__syncthreads_or(TileDigit{bit}.Digit(diff)))
            continue;
        int ranks[Items];
        TileRank<Threads>(tile.rank).RankKeys(keys, ranks, TileDigit{bit});
#pragma unroll
        for (int j = 0; j < Items; ++j)
            tile.cells[ranks[j]] = keys[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j)
            keys[j] = tile.cells[first + j * warp_size];
    }
    __syncthreads();
}

__device__ inline uint32_t joint_cell(float v, PositionParams pos, int a, bool &ok) {
    const float scaled = __fmul_rn(v - pos.lo[a], pos.inv[a]);
    const auto cell = __float2uint_rd(fminf(fmaxf(scaled, 0.f), float(pos.cmax[a])));
    ok &= position_within_bound(v, cell, pos, a);
    return cell;
}

__device__ inline int joint_velocity(float v, const VelocityParams &params, int a, bool &ok) {
    const int value = __float2int_rn(__fmul_rn(v, params.inv[a]));
    ok &= within_float_bound(v, reconstruct_velocity(value, params.step[a]), params.bound[a]);
    ok &= value >= INT16_MIN && value <= INT16_MAX && uint32_t(value + params.offset[a]) < (1u << params.bits);
    return value;
}

// Narrow positions once the joint keys are in order. Sharing storage
// keeps two 4096-row tiles resident on GPUs with 100 KiB per SM.
union MultisetTile {
    struct {
        uint64_t cells[4096];
        TileRank<512>::TempStorage rank;
    } sort;
    TileRuns<uint32_t, 4096, false, 512> runs;
};

__global__ void __launch_bounds__(512, 2)
encode_multiset_tiles(Channels<const float> input, uint32_t n, PositionParams pos, VelocityParams vel,
                      TileSlots output, uint64_t *sorted, uint32_t *status) {
    __shared__ MultisetTile tile;
    const uint32_t begin = blockIdx.x * 4096;
    const uint32_t valid = min(4096u, n - begin);
    const uint32_t first = warp_striped_first<8>();
    uint64_t keys[8];
    bool ok = true;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t i = first + j * warp_size;
        keys[j] = UINT64_MAX;
        if (i < valid) {
            uint32_t q[3];
            QuantizedVelocity velocity;
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                q[a] = joint_cell(input.data[a][begin + i], pos, a, ok);
                velocity.axes[a] = joint_velocity(input.data[3 + a][begin + i], vel, a, ok);
            }
            keys[j] = (uint64_t(morton32(q[0], q[1], q[2])) << vel.key_bits) |
                      (velocity_key(velocity, vel) & ((1ull << vel.key_bits) - 1));
        }
    }
    if (!ok)
        atomicOr(status, needs_exceptions);
    rank_joint<512>(tile.sort, keys, 0, pos.bits + vel.key_bits);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t i = first + j * warp_size;
        if (i < valid)
            sorted[begin + i] = keys[j];
        tile.runs.cells[i] = keys[j] >> vel.key_bits;
    }
    __syncthreads();
    const uint32_t runs = tile_run_starts(tile.runs, valid, 0);
    for (uint32_t i = 0; i < valid; i += superblock) {
        const auto slot = (begin + i) / superblock;
        if (i < runs)
            encode_tile_block(tile.runs, i, min(uint32_t(superblock), runs - i), slot, output, 0);
        else if (!threadIdx.x)
            output.layouts[slot] = {};
    }
}

// The high Hilbert bit is the high X bit. Lower bits of the sort key
// carry the original row within the tile, already in stable input order.
template<int Tile, int Threads>
__global__ void __launch_bounds__(Threads, 2)
encode_lorenzo_tiles(Channels<const float> input, uint32_t n, PositionParams pos, VelocityParams vel,
                     TileSlots output, uint16_t *rows, uint32_t *status) {
    constexpr int items = Tile / Threads;
    constexpr int row_bits = Tile == 4096 ? 12 : 10;
    constexpr int shift = row_bits + 1;
    extern __shared__ __align__(16) unsigned char bytes[];
    auto &tile = *reinterpret_cast<TileRuns<uint64_t, Tile, false, Threads> *>(bytes);
    const uint32_t begin = blockIdx.x * Tile;
    const uint32_t valid = min(uint32_t(Tile), n - begin);
    const uint32_t first = warp_striped_first<items>();
    uint64_t keys[items];
    bool ok = true;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const uint32_t i = first + j * warp_size;
        keys[j] = UINT64_MAX;
        if (i < valid) {
            uint32_t q[3];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                q[a] = joint_cell(input.data[a][begin + i], pos, a, ok);
            }
            const int vx = __float2int_rn(__fmul_rn(input.data[3][begin + i], vel.inv[0]));
            const uint32_t tie = (uint32_t(vx + vel.offset[0]) >> (vel.bits - 1)) & 1;
            keys[j] = (morton(q[0], q[1], q[2]) << shift) | (tie << row_bits) | i;
        }
    }
    if (!ok)
        atomicOr(status, needs_exceptions);
    rank_joint<Threads>(tile, keys, row_bits, pos.bits + shift);
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const uint32_t i = first + j * warp_size;
        if (i < valid)
            rows[begin + i] = keys[j] & (Tile - 1);
        tile.cells[i] = keys[j];
    }
    __syncthreads();
    const uint32_t runs = tile_run_starts(tile, valid, shift);
    for (uint32_t i = 0; i < valid; i += superblock) {
        const auto slot = (begin + i) / superblock;
        if (i < runs)
            encode_tile_block(tile, i, min(uint32_t(superblock), runs - i), slot, output, shift);
        else if (!threadIdx.x)
            output.layouts[slot] = {};
    }
}

// A full warp of 17-bit deltas has an exact 32-bit sum. Evaluate the
// same raw, Rice and exponential candidates as choose_code without
// wide divisions or variable trip counts.
__device__ inline int delta_code(uint32_t value) {
    const int width = warp_width(value);
    int code = raw_code + width;
    uint32_t best = width * warp_size;
    const int center = max(0, 31 - __clz(warp_sum(value) >> 5));
#pragma unroll
    for (int d = -1; d <= 1; ++d) {
        const int k = max(0, center + d);
        const auto zeros = value >> k;
        const auto cost = warp_sum(zeros) + warp_size * (k + 1);
        if (!__any_sync(full_warp, zeros > max_rice_zeros) && cost < best) {
            best = cost;
            code = k;
        }
    }
    const uint32_t lengths = warp_sum(uint32_t(32 - __clz(value)));
    const int exp = max(0, int((lengths + 16) >> 5) - 1);
#pragma unroll
    for (int d = -2; d <= 1; ++d) {
        const int k = max(0, exp + d);
        const auto cost = warp_sum(uint32_t(63 - 2 * __clz(value + (1u << k)) - k));
        if (cost < best) {
            best = cost;
            code = exp_code + k;
        }
    }
    return code;
}

template<int Tile>
__global__ void __launch_bounds__(slice_threads, 4)
encode_lorenzo_slots(const __grid_constant__ Axes<const float> input, uint32_t n,
                     const __grid_constant__ VelocityParams params,
                     const uint16_t *rows, VelocitySlots out, uint32_t *status) {
    using Scan = cub::BlockScan<uint32_t, slice_threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int q[superblock + 1];
    __shared__ uint8_t codes[codes_per_superblock];
    __shared__ uint32_t words[residual_stride];
    const uint32_t slot = blockIdx.x, start = slot * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - start);
    const int a = blockIdx.y;
    const auto *src = input.data[a] + (start & ~(Tile - 1));
    bool ok = true;
    if (!threadIdx.x)
        q[0] = 0;
    for (int i = threadIdx.x; i < residual_stride; i += slice_threads)
        words[i] = 0;
    // For a single-slice tile load consecutive values and permute in
    // shared memory. Larger tiles gather only the rows in this slice.
    if constexpr (Tile == superblock) {
        __shared__ float values[superblock];
#pragma unroll
        for (int j = 0; j < slice_items; ++j) {
            const uint32_t i = threadIdx.x + j * slice_threads;
            if (i < valid)
                values[i] = src[i];
        }
        __syncthreads();
        src = values;
    }
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = threadIdx.x + j * slice_threads;
        if (i < valid) {
            const float v = src[rows[start + i]];
            const int value = joint_velocity(v, params, a, ok);
            q[i + 1] = ok ? value : 0;
        }
    }
    if (!ok)
        atomicOr(status, needs_exceptions);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = threadIdx.x + j * slice_threads;
        const int code = delta_code(i < valid ? zigzag(q[i + 1] - q[i]) : 0);
        if (!(i % warp_size))
            codes[i / warp_size] = code;
    }
    __syncthreads();
    if (threadIdx.x < warp_size)
        out.selectors(slot, a)[threadIdx.x] = codes[threadIdx.x];
    // Pack two independent prefix sums. Even a raw slice uses at most
    // 17 * 1024 bits, so neither the low nor unary lengths overflow.
    uint32_t low[slice_items], lengths[slice_items], offsets[slice_items], total;
    const int code = codes[threadIdx.x * slice_items / warp_size];
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = threadIdx.x * slice_items + j;
        uint32_t value = i < valid ? zigzag(q[i + 1] - q[i]) : 0;
        int width = code - raw_code, unary = 0;
        if (code < raw_code) {
            width = code;
            unary = (value >> width) + 1;
        } else if (code >= exp_code) {
            const int k = code - exp_code;
            value += 1u << k;
            width = 31 - __clz(value);
            unary = width + 1 - k;
        }
        low[j] = value & ((1u << width) - 1);
        lengths[j] = (uint32_t(unary) << 16) | width;
    }
    Scan(scan).ExclusiveSum(lengths, offsets, total);
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        if (lengths[j] >> 16) {
            const uint32_t end = ((offsets[j] + lengths[j]) >> 16) - 1;
            atomicOr(&words[end / 32], 1u << (end % 32));
        }
        const uint32_t bit = (total >> 16) + (offsets[j] & 65535);
        const uint32_t shift = bit % 32;
        if (low[j]) {
            atomicOr(&words[bit / 32], low[j] << shift);
            if (shift + (lengths[j] & 65535) > 32)
                atomicOr(&words[bit / 32 + 1], low[j] >> (32 - shift));
        }
    }
    __syncthreads();
    const uint32_t count = ((total >> 16) + (total & 65535) + 31) / 32;
    if (!threadIdx.x) {
        out.layouts[slot].words[a] = count;
        if (!a) {
            out.layouts[slot].counts = {0, codes_per_superblock, 0};
            out.layouts[slot].words[3] = 0;
        }
    }
    for (uint32_t i = threadIdx.x; i < count; i += slice_threads)
        out.payload(slot, a)[i] = words[i];
}

} // namespace hpz::detail
