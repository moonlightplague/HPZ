#pragma once

#include "joint_tiles.cuh"

namespace hpz::detail {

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
        encode_lorenzo_slots<Tile><<<dim3(superblocks(n), 3), slice_threads, 0, cuda_stream()>>>(
            input.group(3), n, chunk.velocity, ids, out, status);
    }

    DeviceArchive encode(const Fields &fields, const Options &options, uint32_t *status,
                         Storage<uint8_t> &output, const CrcShift *powers) {
        const auto grid = measure_extent(fields, max_chunk, 0, 6, status);
        const auto pos = make_position_params(grid, field_bounds(grid, 0, options.eb_mode, options.eps_pos));
        const auto vel = make_velocity_params(grid, field_bounds(grid, 3, options.eb_mode, options.eps_vel), pos.bits);
        const bool multiset = !vel.shift;
        if (multiset && (vel.key_bits > 32 || options.entropy == Entropy::Token || options.tile != 4096))
            return {};
        if (pos.bits > (multiset ? 32 : 51) || !regular_grid(pos, grid))
            return {};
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
            encode_multiset_tiles<<<(n + 4095) / 4096, 512, 0, cuda_stream()>>>(
                input, n, pos, vel, tiles->view(), keys, status);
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
