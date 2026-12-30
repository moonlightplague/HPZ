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
                const float v = input.data[a][begin + i];
                const float scaled = __fmul_rn(v - pos.lo[a], pos.inv[a]);
                q[a] = __float2uint_rd(fminf(fmaxf(scaled, 0.f), float(pos.cmax[a])));
                ok &= position_within_bound(v, q[a], pos, a);
            }
            const int vx = __float2int_rn(__fmul_rn(input.data[3][begin + i], vel.inv[0]));
            const uint32_t tie = (uint32_t(vx + vel.offset[0]) >> (vel.bits - 1)) & 1;
            keys[j] = (morton(q[0], q[1], q[2]) << shift) | (tie << row_bits) | i;
        }
    }
    if (!ok)
        atomicOr(status, needs_exceptions);
    for (int bit = row_bits; bit < pos.bits + shift; bit += tile_radix) {
        int ranks[items];
        TileRank<Threads>(tile.rank).RankKeys(keys, ranks, TileDigit{bit});
#pragma unroll
        for (int j = 0; j < items; ++j)
            tile.cells[ranks[j]] = keys[j];
        __syncthreads();
        if (bit + tile_radix >= pos.bits + shift)
            break;
#pragma unroll
        for (int j = 0; j < items; ++j)
            keys[j] = tile.cells[first + j * warp_size];
        __syncthreads();
    }
    for (uint32_t i = threadIdx.x; i < valid; i += Threads)
        rows[begin + i] = tile.cells[i] & (Tile - 1);
    const uint32_t runs = tile_run_starts(tile, valid, shift);
    for (uint32_t i = 0; i < valid; i += superblock) {
        const auto slot = (begin + i) / superblock;
        if (i < runs)
            encode_tile_block(tile, i, min(uint32_t(superblock), runs - i), slot, output, shift);
        else if (!threadIdx.x)
            output.layouts[slot] = {};
    }
}

__global__ void __launch_bounds__(slice_threads, 4)
encode_lorenzo_slots(Axes<const float> input, uint32_t n, uint32_t tile, VelocityParams params,
                     const uint16_t *rows, VelocitySlots out, uint32_t *status) {
    __shared__ int q[superblock + 1];
    __shared__ uint8_t codes[codes_per_superblock];
    __shared__ uint32_t bits[codes_per_superblock], words[residual_stride];
    __shared__ WriteScan<slice_items>::TempStorage scan;
    const uint32_t slot = blockIdx.x, start = slot * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - start);
    const int a = blockIdx.y;
    const auto *src = input.data[a] + (start & ~(tile - 1));
    bool ok = true;
    if (!threadIdx.x)
        q[0] = 0;
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = threadIdx.x + j * slice_threads;
        if (i < valid) {
            const float v = src[rows[start + i]];
            const int value = __float2int_rn(__fmul_rn(v, params.inv[a]));
            ok &= velocity_within_bound(v, value, params, a);
            ok &= value >= INT16_MIN && value <= INT16_MAX && uint32_t(value + params.offset[a]) < (1u << params.bits);
            q[i + 1] = ok ? value : 0;
        }
    }
    if (!ok)
        atomicOr(status, needs_exceptions);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < slice_items; ++j) {
        const uint32_t i = threadIdx.x + j * slice_threads;
        const auto code = choose_code<uint32_t>(i < valid ? zigzag(q[i + 1] - q[i]) : 0, warp_size, true);
        if (!(i % warp_size)) {
            codes[i / warp_size] = code.code;
            bits[i / warp_size] = code.bits;
        }
    }
    __syncthreads();
    if (threadIdx.x < warp_size) {
        out.selectors(slot, a)[threadIdx.x] = codes[threadIdx.x];
        const auto count = (warp_sum(bits[threadIdx.x]) + 31) / 32;
        if (!threadIdx.x) {
            bits[0] = count;
            out.layouts[slot].words[a] = count;
            if (!a) {
                out.layouts[slot].counts = {0, codes_per_superblock, 0};
                out.layouts[slot].words[3] = 0;
            }
        }
    }
    __syncthreads();
    if (bits[0]) {
        uint32_t symbols[slice_items];
        int selectors[slice_items];
#pragma unroll
        for (int j = 0; j < slice_items; ++j) {
            const uint32_t i = threadIdx.x * slice_items + j;
            symbols[j] = i < valid ? zigzag(q[i + 1] - q[i]) : 0;
            selectors[j] = codes[i / warp_size];
        }
        write_items(symbols, selectors, bits[0], out.payload(slot, a), words, scan);
    }
}

struct JointEnd {
    TileLayout pos;
    SliceLayout vel;
    uint32_t status;
};

__global__ void joint_boundaries(const TileLayout *pos, const SliceLayout *vel, uint32_t slots,
                                 uint32_t stride, const uint32_t *status, JointEnd *ends, uint32_t chunks) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < chunks) {
        const auto end = min(slots, (i + 1) * stride);
        ends[i] = {pos[end], vel[end], *status};
    }
}

struct VelocityPayload {
    uint8_t *streams[4];
    SliceLayout base;
    uint32_t blocks, selectors[4];
};

__global__ void pack_velocities(VelocitySlots src, const SliceLayout *offsets,
                                const VelocityPayload *chunks, uint32_t stride) {
    const uint32_t slot = blockIdx.x, a = blockIdx.y;
    const auto &p = chunks[slot / stride];
    const auto &from = offsets[slot], &to = offsets[slot + 1];
    const uint32_t code = a == 3 ? from.counts.gap_codes : from.counts.first_codes;
    const uint32_t end = a == 3 ? to.counts.gap_codes : to.counts.first_codes;
    const uint32_t base = a == 3 ? p.base.counts.gap_codes : p.base.counts.first_codes;
    pack_tile_stream(p.streams[a], src.selectors(slot, a), src.payload(slot, a), p.selectors[a],
                     p.blocks, code - base, end - code, slot % stride, from.words[a] - p.base.words[a],
                     to.words[a] - from.words[a]);
}

struct JointWorkspace {
    std::unique_ptr<PositionSlots> tiles;
    uint32_t rows{}, bits{}, tile{};
    Storage<uint64_t> order;
    Storage<uint8_t> codes, temp;
    Storage<uint32_t> words, partials;
    Storage<TileLayout> positions;
    Storage<SliceLayout> slices, velocities;
    Storage<JointEnd> ends;
    Storage<Payload> payloads;
    Storage<VelocityPayload> streams;
    Storage<CrcRegion> regions;

    template<class T, class Add>
    T *scan(Storage<T> &storage, T *input, uint32_t count, Add add) {
        auto *prefix = storage.reserve(count + 1);
        cuda_zero(prefix, sizeof(T));
        size_t bytes = 0;
        auto inclusive = [&](void *scratch) {
            cuda_check(cub::DeviceScan::InclusiveScan(scratch, bytes, input, prefix + 1, add, count, cuda_stream()));
        };
        inclusive(nullptr);
        inclusive(temp.reserve(bytes));
        return prefix;
    }

    template<int Tile, int Threads>
    void lorenzo(Channels<const float> input, Chunk &chunk, VelocitySlots out, uint32_t *status) {
        const auto n = chunk.n;
        auto *ids = reinterpret_cast<uint16_t *>(order.reserve((n + 3) / 4));
        constexpr int bytes = sizeof(TileRuns<uint64_t, Tile, false, Threads>);
        if constexpr (bytes > 48 * 1024)
            cuda_check(cudaFuncSetAttribute(encode_lorenzo_tiles<Tile, Threads>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        encode_lorenzo_tiles<Tile, Threads><<<(n + Tile - 1) / Tile, Threads, bytes, cuda_stream()>>>(
            input, n, chunk.position, chunk.velocity, tiles->view(), ids, status);
        encode_lorenzo_slots<<<dim3(superblocks(n), 3), slice_threads, 0, cuda_stream()>>>(
            input.group(3), n, Tile, chunk.velocity, ids, out, status);
    }

    DeviceArchive encode(const Fields &fields, const Options &options, uint32_t *status,
                         Storage<uint8_t> &output, const CrcShift *powers) {
        const auto grid = measure_extent(fields, max_chunk, 0, 6, status);
        const auto pos = make_position_params(grid, field_bounds(grid, 0, options.eb_mode, options.eps_pos));
        const auto vel = make_velocity_params(grid, field_bounds(grid, 3, options.eb_mode, options.eps_vel), pos.bits);
        const bool multiset = !vel.shift;
        if (multiset && (vel.key_bits > 32 || options.entropy == Entropy::Token || options.tile != 4096))
            return {};
        if (!multiset && (pos.bits > 51 || !regular_grid(pos, grid)))
            return {};
        if (!multiset)
            for (int a = 0; a < 3; ++a)
                if (!std::isfinite(vel.inv[a]))
                    return {};
        auto chunk = make_chunk(uint32_t(fields.n), pos, vel);
        chunk.tile = options.tile;
        chunk.sliced_velocities = multiset;
        const auto n = chunk.n;
        const auto slots = superblocks(n);
        const uint32_t stride = options.chunk / superblock;
        const uint32_t chunks = (slots + stride - 1) / stride;
        if (rows < n || bits < pos.bits || tile < chunk.tile) {
            tiles.reset();
            rows = 0;
            tiles = std::make_unique<PositionSlots>(chunk);
            rows = n;
            bits = pos.bits;
            tile = chunk.tile;
        }
        const uint32_t width = 3 * residual_stride + (multiset ? vel.key_bits * codes_per_superblock : 0);
        VelocitySlots out{codes.reserve(size_t(slots) * velocity_plan_codes),
                          words.reserve(size_t(slots) * width), slices.reserve(slots), width};
        const auto input = InputChunk(fields, 0, n, 6).view();
        cuda_zero(status, sizeof(uint32_t));
        if (multiset) {
            auto *keys = order.reserve(n);
            launch_tiles<uint64_t, false, true>(input, chunk, grid, tiles->view(), keys, nullptr, nullptr, status, {});
            encode_multiset_slots<<<slots, slice_threads, 0, cuda_stream()>>>(keys, n, vel, out);
        } else {
            if (chunk.tile == 1024)
                lorenzo<1024, 256>(input, chunk, out, status);
            else
                lorenzo<4096, 512>(input, chunk, out, status);
            joint_order(chunk.position, chunk.velocity);
        }
        cuda_check(cudaGetLastError());
        auto *pos_prefix = scan(positions, tiles->view().layouts, slots, AddTileLayout{});
        auto *vel_prefix = scan(velocities, out.layouts, slots, AddSliceLayout{});
        auto *boundaries = ends.reserve(chunks);
        joint_boundaries<<<(chunks + 127) / 128, 128, 0, cuda_stream()>>>(
            pos_prefix, vel_prefix, slots, stride, status, boundaries, chunks);
        cuda_check(cudaGetLastError());
        std::vector<JointEnd> totals(chunks);
        cuda_transfer(totals.data(), boundaries, chunks * sizeof(JointEnd), cudaMemcpyDeviceToHost);
        if (totals.back().status)
            return {};

        auto directory = begin_file(options, n, chunks);
        std::vector<CrcRegion> checks(chunks);
        std::vector<Payload> layout(chunks);
        std::vector<VelocityPayload> velocity(chunks);
        std::vector<std::vector<uint8_t>> headers(chunks);
        size_t length = directory.size();
        uint32_t partial_count = 0, max_blocks = 0;
        JointEnd prev{};
        const int axes = multiset ? 4 : 3;
        for (uint32_t i = 0; i < chunks; ++i) {
            auto &p = layout[i];
            auto &v = velocity[i];
            p.base = prev.pos;
            v.base = prev.vel;
            const auto &end = totals[i].pos, &base = prev.pos;
            const auto &slice = totals[i].vel;
            p.size = {end.blocks - base.blocks, end.runs - base.runs, end.particles - base.particles,
                      end.codes - base.codes, end.cell_words - base.cell_words, end.count_words - base.count_words};
            chunk.n = p.size.particles;
            chunk.runs = p.size.runs;
            chunk.cells.device_codes = chunk.counts.device_codes = p.size.codes;
            chunk.cells.device_sizes = chunk.counts.device_sizes = p.size.blocks;
            chunk.cells.word_count = p.size.cell_words;
            chunk.counts.word_count = p.size.count_words;
            chunk.segments = slice.counts.segments - v.base.counts.segments;
            v.blocks = superblocks(chunk.n);
            for (int a = 0; a < axes; ++a) {
                auto &stream = a == 3 ? chunk.gaps : chunk.residuals[a];
                stream.device_sizes = v.blocks;
                stream.device_codes = v.selectors[a] = a == 3 ?
                    slice.counts.gap_codes - v.base.counts.gap_codes :
                    slice.counts.first_codes - v.base.counts.first_codes;
                stream.word_count = slice.words[a] - v.base.words[a];
            }
            auto &r = checks[i];
            r.start = length;
            headers[i] = device_chunk_header(chunk, directory, i, length, r.bytes, r.crc_offset);
            r.blocks = (r.bytes + crc_bytes - 1) / crc_bytes;
            r.partial = partial_count;
            partial_count += r.blocks;
            max_blocks = std::max(max_blocks, r.blocks);
            length += r.bytes;
            prev = totals[i];
        }
        auto *file = output.reserve(length);
        auto *device_layout = payloads.reserve(chunks);
        auto *device_velocity = streams.reserve(chunks);
        auto *device_checks = regions.reserve(chunks);
        auto *partial = partials.reserve(partial_count);
        auto upload = [](void *dst, const void *src, size_t bytes) {
            cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cuda_stream()));
        };
        upload(file, directory.data(), directory.size());
        for (uint32_t i = 0; i < chunks; ++i) {
            auto &p = layout[i];
            auto &v = velocity[i];
            auto *start = file + checks[i].start;
            upload(start, headers[i].data(), headers[i].size());
            p.cells = start + headers[i].size();
            const size_t tables = p.size.codes + 2 * p.size.blocks;
            p.counts = p.cells + tables + 4ull * p.size.cell_words;
            auto *ptr = p.counts + tables + 4ull * p.size.count_words;
            for (int a = 0; a < axes; ++a) {
                v.streams[a] = ptr;
                ptr += v.selectors[a] + 2 * v.blocks + 4ull * (totals[i].vel.words[a] - v.base.words[a]);
            }
            p.totals = ptr;
            p.runs = ptr + 4 * p.size.blocks;
        }
        upload(device_layout, layout.data(), chunks * sizeof(Payload));
        upload(device_velocity, velocity.data(), chunks * sizeof(VelocityPayload));
        upload(device_checks, checks.data(), chunks * sizeof(CrcRegion));
        pack_archive<<<slots, 128, 0, cuda_stream()>>>(tiles->view(), pos_prefix, device_layout, stride);
        pack_velocities<<<dim3(slots, axes), 128, 0, cuda_stream()>>>(out, vel_prefix, device_velocity, stride);
        crc_partials<<<dim3(max_blocks, chunks), crc_threads, 0, cuda_stream()>>>(file, device_checks, partial, powers);
        crc_finish<<<chunks, crc_threads, 0, cuda_stream()>>>(file, device_checks, partial, powers);
        cuda_check(cudaGetLastError());
        cuda_check(cudaStreamSynchronize(cuda_stream()));
        return {file, length};
    }
};

std::vector<uint8_t> joint_host_archive(const Fields &fields, const Options &options) {
    DeviceBuffer<uint32_t> range(12);
    DeviceBuffer<CrcShift> powers(crc_shifts().size());
    powers.upload(crc_shifts().data(), crc_shifts().size());
    Storage<uint8_t> output;
    JointWorkspace workspace;
    const auto archive = workspace.encode(fields, options, range.get(), output, powers.get());
    std::vector<uint8_t> result(archive.size);
    cuda_transfer(result.data(), archive.data, archive.size, cudaMemcpyDeviceToHost);
    return result;
}

} // namespace hpz::detail
