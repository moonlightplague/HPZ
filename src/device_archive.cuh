#pragma once

#include "fast_tiles.cuh"

namespace hpz::detail {

Extent measure_device_xyz(const Fields &fields, uint32_t *scratch) {
    return measure_extent(fields, max_chunk, 0, 3, scratch);
}

// Keep workspace across calls without changing the caller's CUDA pool policy.
template<class T>
struct Storage {
    std::unique_ptr<DeviceBuffer<T>> buffer;
    size_t capacity = 0;

    T *reserve(size_t n) {
        if (n > capacity) {
            buffer.reset();
            capacity = 0;
            buffer = std::make_unique<DeviceBuffer<T>>(n);
            capacity = n;
        }
        return buffer->get();
    }
};

__global__ void chunk_boundaries(const TileLayout *offsets, uint32_t slots, uint32_t stride,
                                 const uint32_t *status, TileLayout *ends, uint32_t chunks) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < chunks)
        ends[i] = *status ? TileLayout{} : offsets[min(slots, (i + 1) * stride)];
}

// The payload has no alignment padding, even after odd selector counts.
template<class T>
__device__ void store_unaligned(uint8_t *dst, T value) {
    memcpy(dst, &value, sizeof(T));
}

__device__ void pack_tile_stream(uint8_t *dst, const uint8_t *codes, const uint32_t *words,
                                  uint32_t selectors, uint32_t blocks, uint32_t code_start,
                                  uint32_t code_count, uint32_t block, uint32_t offset, uint32_t count) {
    if (threadIdx.x < code_count)
        dst[code_start + threadIdx.x] = codes[threadIdx.x];
    if (!threadIdx.x)
        store_unaligned(dst + selectors + 2 * block, uint16_t(count));
    auto *out = dst + selectors + 2 * blocks + size_t(offset) * 4;
    for (uint32_t j = threadIdx.x; j < count; j += blockDim.x)
        store_unaligned(out + 4 * j, words[j]);
}

struct Payload {
    uint8_t *cells, *counts, *totals, *runs;
    TileLayout base, size;
};

__global__ void pack_archive(TileSlots input, const TileLayout *offsets, const Payload *chunks,
                             uint32_t stride) {
    const uint32_t slot = blockIdx.x;
    const auto from = offsets[slot], to = offsets[slot + 1];
    if (from.blocks == to.blocks)
        return;
    const Payload &p = chunks[slot / stride];
    const uint32_t block = from.blocks - p.base.blocks;
    const uint32_t selector = from.codes - p.base.codes;
    const uint32_t count = to.codes - from.codes;
    pack_tile_stream(p.cells, input.cell_codes + slot * codes_per_superblock,
                     input.cells + size_t(slot) * input.cell_stride, p.size.codes, p.size.blocks,
                     selector, count, block, from.cell_words - p.base.cell_words, to.cell_words - from.cell_words);
    pack_tile_stream(p.counts, input.count_codes + slot * codes_per_superblock,
                     input.counts + size_t(slot) * input.count_stride, p.size.codes, p.size.blocks,
                     selector, count, block, from.count_words - p.base.count_words, to.count_words - from.count_words);
    if (!threadIdx.x) {
        store_unaligned(p.totals + block * 4, to.particles - from.particles);
        store_unaligned(p.runs + block * 2, uint16_t(to.runs - from.runs));
    }
}

} // namespace hpz::detail

namespace hpz {

struct DeviceCompressor::Workspace {
    int device;
    detail::DeviceBuffer<uint32_t> range{12};
    std::unique_ptr<detail::PositionSlots> tiles;
    uint32_t rows{}, bits{}, tile{};
    detail::Storage<detail::TileLayout> offsets, ends;
    detail::Storage<uint8_t> scan, output;
    detail::Storage<detail::Payload> payloads;

    explicit Workspace(int id) : device(id) {}

    DeviceArchive staged(const Fields &fields, const Options &options) {
        const auto file = hpz::compress(fields, options);
        auto *result = output.reserve(file.size());
        detail::cuda_transfer(result, file.data(), file.size(), cudaMemcpyHostToDevice);
        return {result, file.size()};
    }

    // FAST six-field chunks use the ordinary encoder, but none of the
    // packed streams or tile tables need to pass through a host archive.
    // Keep just one chunk live. Grow the final archive geometrically if
    // subsequent chunks are larger than the first one.
    DeviceArchive joint(const Fields &fields, const Options &options) {
        using namespace detail;
        const auto grid = measure_extent(fields, options.chunk, 0, 6, range.get());
        const auto position = make_position_params(grid, field_bounds(grid, 0, options.eb_mode, options.eps_pos));
        const auto velocity = make_velocity_params(grid, field_bounds(grid, 3, options.eb_mode, options.eps_vel),
                                                   position.bits);
        if (!velocity.bits || velocity.shift)
            return {};
        const uint32_t chunks = 1 + (fields.n - 1) / options.chunk;
        auto directory = begin_file(options, fields.n, chunks);
        size_t length = directory.size();
        ExecutionStream stream;
        for (uint32_t i = 0; i < chunks; ++i) {
            const size_t offset = size_t(i) * options.chunk;
            const uint32_t n = std::min<uint64_t>(options.chunk, fields.n - offset);
            const auto input = InputChunk(fields, offset, n, 6).view();
            auto chunk = [&] {
                const StreamBinding bind(stream);
                return position.bits + velocity.key_bits <= 32 ?
                    encode_fast_chunk<uint32_t>(input, n, grid, position, velocity, options.tile, options.entropy) :
                    encode_fast_chunk<uint64_t>(input, n, grid, position, velocity, options.tile, options.entropy);
            }();
            if (!chunk.exceptions.empty())
                return {};
            size_t bytes;
            auto header = device_chunk_header(chunk, directory, i, length, bytes);
            if (bytes > SIZE_MAX - length)
                throw std::length_error("HPZ archive too large");
            const size_t end = length + bytes;
            if (output.capacity < end) {
                if (!i) {
                    const size_t estimate = bytes <= (SIZE_MAX - length) / chunks ? length + bytes * chunks : end;
                    output.reserve(estimate);
                } else {
                    Storage<uint8_t> larger;
                    auto *dst = larger.reserve(std::max(end, length + std::min(length, SIZE_MAX - length)));
                    cuda_transfer(dst + directory.size(), output.buffer->get() + directory.size(),
                                  length - directory.size(), cudaMemcpyDeviceToDevice, stream.get());
                    std::swap(output, larger);
                }
            }
            auto *file = output.buffer->get();
            CopyBatch batch;
            auto append = [&](const void *src, size_t count, cudaMemcpyKind kind) {
                if (count > end - length)
                    throw std::logic_error("HPZ device chunk overflow");
                batch.copy(file + length, src, count, kind, stream.get());
                length += count;
            };
            append(header.data(), header.size(), cudaMemcpyHostToDevice);
            auto packed = [&](const Stream &s) {
                if (s.token) {
                    append(s.codes.data(), s.codes.size(), cudaMemcpyHostToDevice);
                    append(s.token_sizes->get(), sizeof(uint16_t) * s.token_blocks, cudaMemcpyDeviceToDevice);
                    append(s.encoded->get(), sizeof(uint32_t) * s.word_count, cudaMemcpyDeviceToDevice);
                } else {
                    const auto *src = reinterpret_cast<const uint8_t *>(s.encoded->get());
                    append(src + s.padding(), stream_bytes(s), cudaMemcpyDeviceToDevice);
                }
            };
            packed(chunk.cells);
            packed(chunk.counts);
            for (const auto &axis : chunk.residuals)
                packed(axis);
            packed(chunk.gaps);
            append(chunk.tile_tables->get(), 6 * chunk.cells.size_count(), cudaMemcpyDeviceToDevice);
            if (length != end)
                throw std::logic_error("HPZ device chunk underflow");
            if (i + 1 == chunks)
                batch.copy(file, directory.data(), directory.size(), cudaMemcpyHostToDevice, stream.get());
            batch.finish();
        }
        return {output.buffer->get(), length};
    }

    DeviceArchive encode(const Fields &fields, const Options &options) {
        using namespace detail;
        const auto grid = measure_device_xyz(fields, range.get());
        Chunk all;
        all.n = uint32_t(fields.n);
        all.tile = options.tile;
        all.position = make_position_params(grid, field_bounds(grid, 0, options.eb_mode, options.eps_pos));
        const uint32_t slots = superblocks(all.n);
        const uint32_t stride = options.chunk / superblock;
        const uint32_t chunks = (slots + stride - 1) / stride;
        // Reserve one fixed-stride slot per superblock. A single global
        // prefix scan gives both tile offsets and per-chunk totals.
        if (rows < all.n || bits < all.position.bits || tile < all.tile) {
            tiles.reset();
            rows = 0;
            tiles = std::make_unique<PositionSlots>(all);
            rows = all.n;
            bits = all.position.bits;
            tile = all.tile;
        }
        auto *prefix = offsets.reserve(slots + 1);
        auto *boundaries = ends.reserve(chunks);
        auto input = InputChunk(fields, 0, all.n, 3).view();
        auto *status = range.get();
        cuda_zero(status, sizeof(uint32_t));
        cuda_zero(prefix, sizeof(TileLayout));
        const auto storage = tiles->view();
        if (all.position.bits <= 32)
            launch_tiles<uint32_t, false, false>(input, all, grid, storage, nullptr, nullptr, nullptr, status, {});
        else
            launch_tiles<uint64_t, false, false>(input, all, grid, storage, nullptr, nullptr, nullptr, status, {});

        size_t bytes = 0;
        auto inclusive = [&](void *temp) {
            cuda_check(cub::DeviceScan::InclusiveScan(temp, bytes, storage.layouts, prefix + 1,
                                                       AddTileLayout{}, slots, cuda_stream()));
        };
        inclusive(nullptr);
        inclusive(scan.reserve(bytes));
        chunk_boundaries<<<(chunks + 127) / 128, 128>>>(prefix, slots, stride, status, boundaries, chunks);
        cuda_check(cudaGetLastError());
        std::vector<TileLayout> totals(chunks);
        cuda_transfer(totals.data(), boundaries, chunks * sizeof(TileLayout), cudaMemcpyDeviceToHost);
        if (!totals.back().particles)
            return staged(fields, options); // Exact exception path or rejected input.
        return finish(fields, options, all, prefix, totals, stride, slots);
    }

    DeviceArchive finish(const Fields &fields, const Options &options, detail::Chunk &chunk,
                         const detail::TileLayout *prefix, const std::vector<detail::TileLayout> &ends,
                         uint32_t stride, uint32_t slots) {
        using namespace detail;
        const uint32_t chunks = ends.size();
        auto directory = begin_file(options, fields.n, chunks);
        std::vector<size_t> starts(chunks);
        std::vector<Payload> layout(chunks);
        std::vector<std::vector<uint8_t>> headers(chunks);
        size_t length = directory.size();
        TileLayout base{};
        for (uint32_t i = 0; i < chunks; ++i) {
            const auto &end = ends[i];
            auto &p = layout[i];
            p.base = base;
            p.size = {end.blocks - base.blocks, end.runs - base.runs, end.particles - base.particles,
                      end.codes - base.codes, end.cell_words - base.cell_words, end.count_words - base.count_words};
            chunk.n = p.size.particles;
            chunk.runs = p.size.runs;
            chunk.cells.device_codes = chunk.counts.device_codes = p.size.codes;
            chunk.cells.device_sizes = chunk.counts.device_sizes = p.size.blocks;
            chunk.cells.word_count = p.size.cell_words;
            chunk.counts.word_count = p.size.count_words;
            starts[i] = length;
            size_t bytes;
            headers[i] = device_chunk_header(chunk, directory, i, length, bytes);
            length += bytes;
            base = end;
        }
        auto *file = output.reserve(length);
        auto *device_layout = payloads.reserve(chunks);
        auto upload = [](void *dst, const void *src, size_t bytes) {
            cuda_check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cuda_stream()));
        };
        upload(file, directory.data(), directory.size());
        for (uint32_t i = 0; i < chunks; ++i) {
            auto &p = layout[i];
            auto *start = file + starts[i];
            upload(start, headers[i].data(), headers[i].size());
            p.cells = start + headers[i].size();
            const size_t tables = p.size.codes + 2 * p.size.blocks;
            p.counts = p.cells + tables + 4ull * p.size.cell_words;
            p.totals = p.counts + tables + 4ull * p.size.count_words;
            p.runs = p.totals + 4 * p.size.blocks;
        }
        upload(device_layout, layout.data(), chunks * sizeof(Payload));
        pack_archive<<<slots, 128>>>(tiles->view(), prefix, device_layout, stride);
        cuda_check(cudaGetLastError());
        cuda_check(cudaStreamSynchronize(nullptr));
        return {file, length};
    }
};

DeviceCompressor::DeviceCompressor() = default;
DeviceCompressor::~DeviceCompressor() = default;

DeviceArchive DeviceCompressor::compress(const Fields &fields, const Options &options) {
    using namespace detail;
    if (!fields.on_device)
        throw std::invalid_argument("DeviceCompressor requires device input");
    Extent domain;
    validate_compression(fields, options, domain);
    const DeviceGuard device(options.device);
    if (!workspace_ || workspace_->device != options.device)
        workspace_ = std::make_unique<Workspace>(options.device);
    if (fields.n && !options.positions_only && options.mode == Mode::Fast && !options.domain) {
        try {
            auto archive = workspace_->joint(fields, options);
            if (archive.data)
                return archive;
        } catch (const CudaError &failure) {
            if (failure.code != cudaErrorMemoryAllocation)
                throw;
            cudaGetLastError();
            workspace_->output = {};
        }
        return workspace_->staged(fields, options);
    }
    // A 63-bit key needs up to 63/32 words per row in the uint32 scan.
    if (!fields.n || fields.n > INT32_MAX || !options.positions_only || options.mode != Mode::Fast ||
        options.domain || options.chunk % options.tile)
        return workspace_->staged(fields, options);
    return workspace_->encode(fields, options);
}

} // namespace hpz
