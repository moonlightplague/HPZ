#pragma once

#include "sliced_velocity.cuh"
#include "quantization.cuh"

#include <cub/block/block_exchange.cuh>
#include <cub/block/block_radix_rank.cuh>
#include <cub/block/block_radix_sort.cuh>

#include <algorithm>
#include <type_traits>

namespace hpz::detail {

struct TileLayout {
    uint32_t blocks{}, runs{}, particles{}, codes{}, cell_words{}, count_words{};
};

struct AddTileLayout {
    __host__ __device__ TileLayout operator()(TileLayout a, TileLayout b) const {
        return {a.blocks + b.blocks, a.runs + b.runs, a.particles + b.particles, a.codes + b.codes,
                a.cell_words + b.cell_words, a.count_words + b.count_words};
    }
};

struct TileSlots {
    uint8_t *cell_codes, *count_codes;
    uint32_t *cells, *counts;
    uint32_t cell_stride, count_stride;
    TileLayout *layouts;
    uint64_t *bases;
};

template<class Key, int Tile, int Threads>
struct PositionTileScratch {
    using Scan = cub::BlockScan<uint32_t, Threads>;
    uint16_t starts[Tile + 1];
    uint32_t masks[Tile / warp_size], ranks[Tile / warp_size];
    union {
        typename Scan::TempStorage run_scan;
        typename WriteScan<superblock / Threads>::TempStorage word_scan;
    };
    uint32_t bits[2][codes_per_superblock];
    uint8_t selectors[2][codes_per_superblock];
    uint32_t words[superblock * sizeof(Key) / sizeof(uint32_t)];
};

constexpr int tile_radix = 6;
template<int Threads>
using TileRank = cub::BlockRadixRankMatch<Threads, tile_radix, false>;

struct TileDigit {
    int shift;
    template<class Key>
    __device__ uint32_t Digit(Key key) const {
        return (key >> shift) & ((1u << tile_radix) - 1);
    }
};

template<class Key, int Tile, bool HasVelocity, int Threads>
struct TileRuns {
    Key cells[Tile];
    union {
        typename TileRank<Threads>::TempStorage rank;
        PositionTileScratch<Key, Tile, Threads> position;
        std::conditional_t<HasVelocity, VelocityPlanScratch<uint32_t>, uint8_t> narrow_velocities;
        std::conditional_t<HasVelocity, VelocityPlanScratch<uint64_t>, uint8_t> wide_velocities;
    };
};

template<int Items>
__device__ uint32_t warp_striped_first() {
    return threadIdx.x / warp_size * (warp_size * Items) + threadIdx.x % warp_size;
}

template<class Key, int Tile, bool HasVelocity, int Threads, int Items>
__device__ void rank_tile(TileRuns<Key, Tile, HasVelocity, Threads> &tile, Key (&keys)[Items], int bits) {
    const uint32_t first = warp_striped_first<Items>();
    // Rank warp-striped keys a digit at a time, least significant first.
    // The all-ones sentinel stays behind every real key, including ties.
    for (int bit = 0; bit < bits; bit += tile_radix) {
        int ranks[Items];
        TileRank<Threads>(tile.rank).RankKeys(keys, ranks, TileDigit{bit});
#pragma unroll
        for (int j = 0; j < Items; ++j)
            tile.cells[ranks[j]] = keys[j];
        __syncthreads();
        if (bit + tile_radix >= bits)
            break;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            keys[j] = tile.cells[first + j * warp_size];
        __syncthreads();
    }
}

template<class Key, int Tile, bool HasVelocity, int Threads>
__device__ uint32_t tile_run_starts(TileRuns<Key, Tile, HasVelocity, Threads> &tile, uint32_t n, int shift) {
    const uint32_t lane = threadIdx.x % warp_size;
    for (int stripe = 0; stripe < Tile; stripe += Threads) {
        const uint32_t i = stripe + threadIdx.x;
        const bool start = i < n && (i == 0 || (tile.cells[i] >> shift) != (tile.cells[i - 1] >> shift));
        const uint32_t flags = __ballot_sync(full_warp, start);
        if (lane == 0)
            tile.position.masks[i / warp_size] = flags;
    }
    __syncthreads();
    const uint32_t flagged = threadIdx.x < Tile / warp_size ? __popc(tile.position.masks[threadIdx.x]) : 0;
    uint32_t rank, runs;
    typename PositionTileScratch<Key, Tile, Threads>::Scan(tile.position.run_scan).ExclusiveSum(flagged, rank, runs);
    if (threadIdx.x < Tile / warp_size)
        tile.position.ranks[threadIdx.x] = rank;
    if (threadIdx.x == 0)
        tile.position.starts[runs] = n;
    __syncthreads();

    for (int stripe = 0; stripe < Tile; stripe += Threads) {
        const uint32_t i = stripe + threadIdx.x;
        const uint32_t flags = tile.position.masks[i / warp_size];
        const uint32_t bit = 1u << lane;
        if (flags & bit)
            tile.position.starts[tile.position.ranks[i / warp_size] + __popc(flags & (bit - 1))] = i;
    }
    __syncthreads();
    return runs;
}

template<class Key, int Tile, bool HasVelocity, int Threads>
__device__ uint64_t cell_residual(const TileRuns<Key, Tile, HasVelocity, Threads> &tile, uint32_t i, uint32_t begin, int shift) {
    const Key key = tile.cells[tile.position.starts[i]] >> shift;
    return i == begin ? uint64_t(key) : uint64_t(key) - (tile.cells[tile.position.starts[i - 1]] >> shift) - 1;
}

template<class Key, int Tile, bool HasVelocity, int Threads>
__device__ uint32_t run_residual(const TileRuns<Key, Tile, HasVelocity, Threads> &tile, uint32_t i) {
    return tile.position.starts[i + 1] - tile.position.starts[i] - 1;
}

template<class Key, int Tile, bool HasVelocity, int Threads>
__device__ void encode_tile_block(TileRuns<Key, Tile, HasVelocity, Threads> &tile, uint32_t begin, uint32_t valid,
                                  uint32_t slot, TileSlots output, int shift) {
    const uint32_t codes = (valid + warp_size - 1) / warp_size;
    const uint32_t warp = threadIdx.x / warp_size;
    const uint32_t lane = threadIdx.x % warp_size;
    uint8_t *cell_codes = output.cell_codes + slot * codes_per_superblock;
    uint8_t *count_codes = output.count_codes + slot * codes_per_superblock;
    for (uint32_t task = warp; task < 2 * codes; task += Threads / warp_size) {
        const bool count = task >= codes;
        const uint32_t group = count ? task - codes : task;
        const uint32_t first = group * warp_size;
        const uint32_t active = min(uint32_t(warp_size), valid - first);
        const uint32_t i = begin + first + lane;
        WarpCode plan;
        if (count) {
            const uint32_t value = lane < active ? run_residual(tile, i) : 0;
            plan = choose_code<uint32_t>(value, active, lane < active);
        } else {
            const uint64_t value = lane < active ? cell_residual(tile, i, begin, shift) : 0;
            plan = choose_code<uint64_t>(value, active, lane < active);
        }
        if (lane == 0) {
            tile.position.selectors[count][group] = plan.code;
            tile.position.bits[count][group] = plan.bits;
        }
    }
    __syncthreads();
    if (threadIdx.x < codes) {
        cell_codes[lane] = tile.position.selectors[0][lane];
        count_codes[lane] = tile.position.selectors[1][lane];
    }
    if (warp < 2) {
        const uint32_t sum = warp_sum(lane < codes ? tile.position.bits[warp][lane] : 0);
        if (lane == 0)
            tile.position.bits[warp][0] = (sum + 31) / 32;
    }
    __syncthreads();
    const uint32_t cells = tile.position.bits[0][0], counts = tile.position.bits[1][0];
    if (threadIdx.x == 0)
        output.layouts[slot] = {1, valid, uint32_t(tile.position.starts[begin + valid] - tile.position.starts[begin]),
                                codes, cells, counts};

    constexpr int tile_run_items = superblock / Threads;
    const uint32_t offset = threadIdx.x * tile_run_items;
    const uint32_t code_index = offset / warp_size;
    if (cells) {
        uint64_t symbols[tile_run_items]{};
        int selectors[tile_run_items];
        const int code = code_index < codes ? tile.position.selectors[0][code_index] : raw_code;
#pragma unroll
        for (int j = 0; j < tile_run_items; ++j) {
            const bool active = offset + j < valid;
            symbols[j] = active ? cell_residual(tile, begin + offset + j, begin, shift) : 0;
            selectors[j] = active ? code : raw_code;
        }
        write_items(symbols, selectors, cells, output.cells + uint64_t(slot) * output.cell_stride,
                    tile.position.words, tile.position.word_scan);
    }
    if (counts) {
        uint32_t symbols[tile_run_items]{};
        int selectors[tile_run_items];
        const int code = code_index < codes ? tile.position.selectors[1][code_index] : raw_code;
#pragma unroll
        for (int j = 0; j < tile_run_items; ++j) {
            const bool active = offset + j < valid;
            symbols[j] = active ? run_residual(tile, begin + offset + j) : 0;
            selectors[j] = active ? code : raw_code;
        }
        write_items(symbols, selectors, counts, output.counts + uint64_t(slot) * output.count_stride,
                    tile.position.words, tile.position.word_scan);
    }
    __syncthreads();
}

template<class Key, int Tile, bool TrackRows, bool HasVelocity>
struct TileSort {
    // Keep eight keys per thread for large joint tiles. Plan velocity
    // slices separately so the 512-thread sort needs no velocity scratch.
    static constexpr bool separate_plan = sizeof(Key) == 8 && Tile == 4096 && !TrackRows && HasVelocity;
    static constexpr bool large_xyz = sizeof(Key) == 4 && Tile == 4096 && !TrackRows && !HasVelocity;
    static constexpr int threads = separate_plan || large_xyz ? 512 : 256;
    static constexpr int items = Tile / threads;
    using Row = std::conditional_t<TrackRows, uint32_t, cub::NullType>;
    using Sort = cub::BlockRadixSort<Key, threads, items, Row, 5>;
    using Exchange = cub::BlockExchange<Key, threads, items>;
    union Scratch {
        typename Sort::TempStorage sort;
        typename Exchange::TempStorage exchange;
        TileRuns<Key, Tile, HasVelocity && !separate_plan, threads> runs;
    };
};

template<class Key, int Tile, bool TrackRows, bool HasVelocity>
__global__ void __launch_bounds__(TileSort<Key, Tile, TrackRows, HasVelocity>::threads, 2)
encode_tiles(Channels<const float> input, uint32_t n, Extent grid, PositionParams position,
             VelocityParams velocity, TileSlots output, Key *sorted_keys, uint32_t *sorted_rows,
             uint8_t *exception_masks, uint32_t *status, VelocityPlans plan) {
    using Sort = TileSort<Key, Tile, TrackRows, HasVelocity>;
    constexpr int items = Sort::items;
    constexpr int block_threads = Sort::threads;
    extern __shared__ __align__(16) unsigned char bytes[];
    auto &scratch = *reinterpret_cast<typename Sort::Scratch *>(bytes);
    const uint32_t begin = blockIdx.x * Tile;
    const uint32_t valid = min(uint32_t(Tile), n - begin);
    Key keys[items];
    typename Sort::Row rows[items]{};
    uint32_t errors = 0;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const uint32_t i = Sort::separate_plan ? warp_striped_first<items>() + j * warp_size
                                               : j * block_threads + threadIdx.x;
        keys[j] = ~Key(0);
        if (i < valid) {
            const auto particle = quantize_particle<Key, HasVelocity>(input, begin + i, grid, position, velocity);
            keys[j] = static_cast<Key>(particle.key);
            errors |= (particle.invalid ? invalid_input : 0) | (particle.exceptions ? needs_exceptions : 0);
            if constexpr (TrackRows)
                exception_masks[begin + i] = particle.exceptions;
        }
        if constexpr (TrackRows)
            rows[j] = begin + threadIdx.x * items + j;
    }
    if (errors)
        atomicOr(status, errors);

    const int key_bits = position.bits + velocity.key_bits;
    if constexpr (Sort::separate_plan) {
        rank_tile(scratch.runs, keys, key_bits);
        for (uint32_t i = threadIdx.x; i < valid; i += block_threads)
            sorted_keys[begin + i] = scratch.runs.cells[i];
    } else {
        typename Sort::Exchange(scratch.exchange).StripedToBlocked(keys, keys);
        __syncthreads();
        // CUB's stable sort keeps any real keys equal to the padding sentinel first.
        if constexpr (TrackRows)
            typename Sort::Sort(scratch.sort).SortBlockedToStriped(keys, rows, 0, key_bits);
        else
            typename Sort::Sort(scratch.sort).SortBlockedToStriped(keys, 0, key_bits);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < items; ++j) {
            const uint32_t i = j * block_threads + threadIdx.x;
            scratch.runs.cells[i] = keys[j];
            if (i < valid) {
                if constexpr (HasVelocity) {
                    if (sorted_keys)
                        sorted_keys[begin + i] = keys[j];
                }
                if constexpr (TrackRows)
                    sorted_rows[begin + i] = rows[j];
            }
        }
        __syncthreads();
    }

    const uint32_t runs = tile_run_starts(scratch.runs, valid, velocity.key_bits);
    const uint32_t slots = (valid + superblock - 1) / superblock;
    const uint32_t slot = blockIdx.x * (Tile / superblock);
    for (uint32_t sb = 0; sb < slots; ++sb) {
        const uint32_t first = sb * superblock;
        if (first < runs) {
            encode_tile_block(scratch.runs, first, min(uint32_t(superblock), runs - first),
                              slot + sb, output, velocity.key_bits);
        } else if (threadIdx.x == 0) {
            output.layouts[slot + sb] = {};
        }
    }
    if constexpr (HasVelocity && !Sort::separate_plan) {
        if (plan.layouts) {
            __syncthreads();
            for (uint32_t sb = 0; sb < slots; ++sb) {
                const uint32_t first = sb * superblock;
                const uint32_t count = min(uint32_t(superblock), valid - first);
                uint8_t *codes = plan.codes + (slot + sb) * velocity_plan_codes;
                SliceLayout &layout = plan.layouts[slot + sb];
                if (velocity.key_bits <= 32) {
                    plan_velocity_slice(scratch.runs.cells + first, count, velocity, codes, layout,
                                        scratch.runs.narrow_velocities);
                } else {
                    plan_velocity_slice(scratch.runs.cells + first, count, velocity, codes, layout,
                                        scratch.runs.wide_velocities);
                }
            }
        }
    }
}

struct TileBlock {
    uint32_t particles;
    uint16_t runs;
};

struct PackedTiles {
    PackedStream cells, counts;
    TileBlock *blocks;
};

__global__ void compact_tiles(TileSlots input, const TileLayout *offsets, PackedTiles output) {
    const uint32_t slot = blockIdx.x;
    const TileLayout from = offsets[slot], to = offsets[slot + 1];
    if (from.blocks == to.blocks)
        return;
    const uint32_t cell_count = to.cell_words - from.cell_words;
    const uint32_t run_count = to.count_words - from.count_words;
    if (threadIdx.x == 0) {
        output.blocks[from.blocks] = {to.particles - from.particles, uint16_t(to.runs - from.runs)};
        output.cells.sizes[from.blocks] = uint16_t(cell_count);
        output.counts.sizes[from.blocks] = uint16_t(run_count);
    }
    for (uint32_t i = threadIdx.x; i < to.codes - from.codes; i += blockDim.x) {
        output.cells.codes[from.codes + i] = input.cell_codes[slot * codes_per_superblock + i];
        output.counts.codes[from.codes + i] = input.count_codes[slot * codes_per_superblock + i];
    }
    for (uint32_t i = threadIdx.x; i < cell_count; i += blockDim.x)
        output.cells.words[from.cell_words + i] = input.cells[uint64_t(slot) * input.cell_stride + i];
    for (uint32_t i = threadIdx.x; i < run_count; i += blockDim.x)
        output.counts.words[from.count_words + i] = input.counts[uint64_t(slot) * input.count_stride + i];
}

constexpr int local_threads = 512;
constexpr int local_items = local_tile_size / local_threads;
using LocalReduce = cub::BlockReduce<OrderedRange, local_threads>;

union LocalScratch {
    LocalReduce::TempStorage reduce;
    TileRuns<uint32_t, local_tile_size, false, local_threads> narrow;
    TileRuns<uint64_t, local_tile_size, false, local_threads> wide;
};

template<class Key>
__device__ void encode_local_runs(TileRuns<Key, local_tile_size, false, local_threads> &tile,
                                   uint32_t (&q)[local_items][3], uint32_t valid,
                                   int bits, TileSlots output) {
    Key keys[local_items];
    const uint32_t first = warp_striped_first<local_items>();
#pragma unroll
    for (int j = 0; j < local_items; ++j) {
        if constexpr (sizeof(Key) == 4)
            keys[j] = morton32(q[j][0], q[j][1], q[j][2]);
        else
            keys[j] = morton(q[j][0], q[j][1], q[j][2]);
        if (first + j * warp_size >= valid)
            keys[j] = ~Key(0);
    }
    rank_tile(tile, keys, bits);
    const uint32_t runs = tile_run_starts(tile, valid, 0);
    for (uint32_t start = 0; start < valid; start += superblock) {
        const uint32_t slot = (blockIdx.x * local_tile_size + start) / superblock;
        if (start < runs)
            encode_tile_block(tile, start, min(uint32_t(superblock), runs - start), slot, output, 0);
        else if (!threadIdx.x)
            output.layouts[slot] = {};
    }
}

__global__ void __launch_bounds__(local_threads)
encode_local_xyz(Channels<const float> input, uint32_t n, Extent grid, PositionParams pos,
                 TileSlots output, uint32_t *status) {
    extern __shared__ __align__(16) unsigned char bytes[];
    auto &scratch = *reinterpret_cast<LocalScratch *>(bytes);
    __shared__ OrderedRange bounds[3];
    const uint32_t begin = blockIdx.x * local_tile_size;
    const uint32_t valid = min(local_tile_size, n - begin);
    const uint32_t first = warp_striped_first<local_items>();
    uint32_t q[local_items][3]{};
    uint32_t errors = 0;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        OrderedRange span;
#pragma unroll
        for (int j = 0; j < local_items; ++j) {
            const uint32_t i = first + j * warp_size;
            if (i < valid) {
                const float v = input.data[a][begin + i];
                if (!(v >= pos.lo[a] && v <= grid.hi[a])) {
                    errors |= invalid_input;
                    continue;
                }
                bool ok = true;
                const uint32_t c = quantize_position(v, pos, a, ok);
                if (!ok)
                    errors |= needs_exceptions;
                q[j][a] = c;
                span = MergeRanges{}(span, {c, c});
            }
        }
        const auto range = LocalReduce(scratch.reduce).Reduce(span, MergeRanges{});
        if (!threadIdx.x)
            bounds[a] = range;
        __syncthreads();
    }
    if (__syncthreads_or(errors)) {
        if (errors)
            atomicOr(status, errors);
        // The device writer scans slot layouts before checking the retry flag.
        if (threadIdx.x * superblock < valid)
            output.layouts[blockIdx.x * local_tile_slots + threadIdx.x] = {};
        return;
    }
    if (!threadIdx.x)
        output.bases[blockIdx.x] = morton(bounds[0].lo, bounds[1].lo, bounds[2].lo);
#pragma unroll
    for (int j = 0; j < local_items; ++j)
#pragma unroll
        for (int a = 0; a < 3; ++a)
            q[j][a] -= bounds[a].lo;
    // The componentwise maximum bounds every translated key, even when
    // no single particle attains all three maxima.
    const uint64_t last = morton(bounds[0].hi - bounds[0].lo, bounds[1].hi - bounds[1].lo,
                                 bounds[2].hi - bounds[2].lo);
    const int bits = 64 - __clzll(last | 1);
    if (bits <= 32)
        encode_local_runs(scratch.narrow, q, valid, bits, output);
    else
        encode_local_runs(scratch.wide, q, valid, bits, output);
}

constexpr int xyz_threads = 256;
constexpr int xyz_items = superblock / xyz_threads;
template<class Key>
__global__ void __launch_bounds__(xyz_threads, 3)
encode_xyz(Channels<const float> input, uint32_t n, Extent grid, PositionParams pos,
           TileSlots output, uint32_t *status) {
    using Tile = TileRuns<Key, superblock, false, xyz_threads>;
    __shared__ Tile tile;
    const uint32_t begin = blockIdx.x * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - begin);
    const uint32_t first = warp_striped_first<xyz_items>();
    Key keys[xyz_items];
    // Try the same first candidate as quantize_position. If any value needs
    // repair or validation, the caller retries with the full row-tracking path.
    bool ok = true;
#pragma unroll
    for (int j = 0; j < xyz_items; ++j) {
        const uint32_t i = first + j * warp_size;
        keys[j] = ~Key(0);
        if (i < valid) {
            uint32_t q[3];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const float v = input.data[a][begin + i];
                const float scaled = __fmul_rn(v - pos.lo[a], pos.inv[a]);
                const uint32_t c = __float2uint_rd(fminf(fmaxf(scaled, 0.0f), float(pos.cmax[a])));
                const float r = reconstruct_position(c, pos, a);
                ok &= within_float_bound(v, r, pos.bound[a]);
                ok &= v >= pos.lo[a] && v <= grid.hi[a];
                q[a] = c;
            }
            if constexpr (sizeof(Key) == 4)
                keys[j] = morton32(q[0], q[1], q[2]);
            else
                keys[j] = morton(q[0], q[1], q[2]);
        }
    }
    if (__syncthreads_or(!ok)) {
        if (threadIdx.x == 0) {
            atomicOr(status, needs_exceptions);
            // The device writer scans before collecting the retry flag.
            output.layouts[blockIdx.x] = {};
        }
        return;
    }

    rank_tile(tile, keys, pos.bits);
    const uint32_t runs = tile_run_starts(tile, valid, 0);
    encode_tile_block(tile, 0, runs, blockIdx.x, output, 0);
}

// The common quantizer only needs float arithmetic when both the span
// and reciprocal fit in float. Keep the general path for extreme grids.
inline bool regular_grid(const PositionParams &pos, const Extent &grid) {
    for (int a = 0; a < 3; ++a)
        if (!std::isfinite(grid.hi[a] - pos.lo[a]) || !std::isfinite(pos.inv[a]))
            return false;
    return true;
}

template<class Key, int Tile, bool TrackRows, bool HasVelocity>
void run_tiles(Channels<const float> input, const Chunk &chunk, Extent grid, TileSlots output,
               Key *keys, uint32_t *rows, uint8_t *masks, uint32_t *status, VelocityPlans plan) {
    using Sort = TileSort<Key, Tile, TrackRows, HasVelocity>;
    if constexpr (Tile == superblock && !HasVelocity && !TrackRows) {
        if (regular_grid(chunk.position, grid)) {
            encode_xyz<Key><<<superblocks(chunk.n), xyz_threads, 0, cuda_stream()>>>(
                input, chunk.n, grid, chunk.position, output, status);
            cuda_check(cudaGetLastError());
            return;
        }
    }
    constexpr int shared = sizeof(typename Sort::Scratch);
    const uint32_t tiles = (chunk.n + Tile - 1) / Tile;
    if constexpr (shared > 48 * 1024) {
        cuda_check(cudaFuncSetAttribute(encode_tiles<Key, Tile, TrackRows, HasVelocity>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    }
    encode_tiles<Key, Tile, TrackRows, HasVelocity><<<tiles, Sort::threads, shared, cuda_stream()>>>(
        input, chunk.n, grid, chunk.position, chunk.velocity, output, keys, rows, masks, status, plan);
    cuda_check(cudaGetLastError());
}

template<class Key, bool TrackRows, bool HasVelocity>
void launch_tiles(Channels<const float> input, const Chunk &chunk, Extent grid, TileSlots output,
                  Key *keys, uint32_t *rows, uint8_t *masks, uint32_t *status, VelocityPlans plan) {
    if constexpr (!TrackRows && !HasVelocity) {
        if (chunk.local_offsets) {
            constexpr int shared = sizeof(LocalScratch);
            if constexpr (shared > 48 * 1024)
                cuda_check(cudaFuncSetAttribute(encode_local_xyz, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
            encode_local_xyz<<<local_tile_count(chunk.n), local_threads, shared, cuda_stream()>>>(
                input, chunk.n, grid, chunk.position, output, status);
            cuda_check(cudaGetLastError());
            return;
        }
    }
    switch (chunk.tile) {
        case 1024:
            return run_tiles<Key, 1024, TrackRows, HasVelocity>(input, chunk, grid, output, keys, rows, masks, status, plan);
        case 2048:
            return run_tiles<Key, 2048, TrackRows, HasVelocity>(input, chunk, grid, output, keys, rows, masks, status, plan);
        default:
            return run_tiles<Key, 4096, TrackRows, HasVelocity>(input, chunk, grid, output, keys, rows, masks, status, plan);
    }
}

template<class Key, bool TrackRows>
uint32_t encode_tile_slots(Channels<const float> input, const Chunk &chunk, Extent grid, TileSlots output,
                           Key *keys, uint32_t *rows, uint8_t *masks, VelocityPlans plan) {
    DeviceBuffer<uint32_t> status(1);
    cuda_zero(status.get(), sizeof(uint32_t));
    if (chunk.velocity.bits)
        launch_tiles<Key, TrackRows, true>(input, chunk, grid, output, keys, rows, masks, status.get(), plan);
    else
        launch_tiles<Key, TrackRows, false>(input, chunk, grid, output, keys, rows, masks, status.get(), plan);
    uint32_t result;
    status.download(&result, 1);
    if (result & invalid_input)
        throw std::invalid_argument("A particle value is nonfinite or a position is outside the domain");
    return result;
}

class PositionSlots {
public:
    explicit PositionSlots(const Chunk &chunk)
        : slots_(superblocks(chunk.n)), cell_stride_(chunk.position.bits * codes_per_superblock),
          count_stride_(__builtin_ctz(chunk.tile) * codes_per_superblock),
          cell_codes_(size_t(slots_) * codes_per_superblock), count_codes_(size_t(slots_) * codes_per_superblock),
          cells_(size_t(slots_) * cell_stride_), counts_(size_t(slots_) * count_stride_), layouts_(slots_),
          bases_(chunk.local_offsets ? local_tile_count(chunk.n) : 0) {}

    TileSlots view() const {
        return {cell_codes_.get(), count_codes_.get(), cells_.get(), counts_.get(),
                cell_stride_, count_stride_, layouts_.get(), bases_.get()};
    }

    void compact(Chunk &chunk) const {
        DeviceBuffer<TileLayout> offsets(slots_ + 1);
        cuda_zero(offsets.get(), sizeof(TileLayout));
        with_cub_storage([&](void *temp, size_t &bytes) {
            return cub::DeviceScan::InclusiveScan(temp, bytes, layouts_.get(), offsets.get() + 1,
                                                  AddTileLayout{}, slots_, cuda_stream());
        });
        TileLayout total;
        cuda_transfer(&total, offsets.get() + slots_, sizeof(total), cudaMemcpyDeviceToHost);
        DeviceBuffer<TileBlock> blocks(total.blocks);
        const PackedTiles output{chunk.cells.allocate_packed(total.codes, total.blocks, total.cell_words),
                                 chunk.counts.allocate_packed(total.codes, total.blocks, total.count_words),
                                 blocks.get()};
        compact_tiles<<<slots_, 128, 0, cuda_stream()>>>(view(), offsets.get(), output);
        cuda_check(cudaGetLastError());

        if (chunk.local_offsets) {
            chunk.tile_bases.resize(local_tile_count(chunk.n));
            bases_.download(chunk.tile_bases.data(), chunk.tile_bases.size());
        }
        chunk.runs = total.runs;
        std::vector<TileBlock> metadata(total.blocks);
        blocks.download(metadata.data(), total.blocks);
        chunk.tile_runs.reserve(total.blocks);
        chunk.totals.reserve(total.blocks);
        for (const TileBlock &block : metadata) {
            chunk.tile_runs.push_back(block.runs);
            chunk.totals.push_back(block.particles);
        }
    }

private:
    uint32_t slots_, cell_stride_, count_stride_;
    DeviceBuffer<uint8_t> cell_codes_, count_codes_;
    DeviceBuffer<uint32_t> cells_, counts_;
    DeviceBuffer<TileLayout> layouts_;
    DeviceBuffer<uint64_t> bases_;
};

} // namespace hpz::detail
