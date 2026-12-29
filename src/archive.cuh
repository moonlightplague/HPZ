#pragma once

#include "layout.hpp"

#include <algorithm>
#include <type_traits>

namespace hpz::detail {

// File records are unaligned little-endian byte sequences.
struct Writer {
    uint8_t *p;
    __host__ __device__ void push_back(uint8_t b) { *p++ = b; }
};

template<class UInt, class Out>
__host__ __device__ void put(Out &bytes, UInt value) {
    static_assert(std::is_unsigned_v<UInt>);
    for (size_t i = 0; i < sizeof(UInt); ++i) {
        bytes.push_back(static_cast<uint8_t>(value));
        if constexpr (sizeof(UInt) > 1)
            value >>= 8;
    }
}

template<class Float, class Out>
__host__ __device__ void put_float(Out &bytes, Float value) {
    std::conditional_t<sizeof(Float) == 4, uint32_t, uint64_t> bits;
    memcpy(&bits, &value, sizeof(value));
    put(bytes, bits);
}


__host__ __device__ inline void file_header(uint8_t *dst, uint64_t n, uint32_t chunks, uint16_t flags,
                                           uint8_t mode, double pos, double vel) {
    Writer file{dst};
    put<uint32_t>(file, 0x015a5048u);
    put<uint16_t>(file, 2);
    put(file, flags);
    put(file, n);
    put(file, chunks);
    put(file, mode);
    put<uint8_t>(file, 1);
    put<uint16_t>(file, 0);
    put_float(file, pos);
    put_float(file, vel);
}

__global__ void start_archive(uint8_t *dst, uint64_t n, uint32_t chunks, uint16_t flags,
                              uint8_t mode, double pos, double vel) {
    file_header(dst, n, chunks, flags, mode, pos, vel);
}

struct DeviceStream {
    const uint8_t *data;
    uint32_t codes, blocks;
    uint64_t words;
    bool token;
    __host__ __device__ size_t bytes() const { return codes + 2ull * blocks + 4ull * words; }
};

struct Record {
    PositionParams position;
    VelocityParams velocity;
    Scheme scheme;
    uint32_t n, runs, segments, tile, exception_count;
    bool sliced_velocities;
    DeviceStream streams[6];
    const uint32_t *totals;
    const uint16_t *tile_runs;
    const Exception *exceptions;

    __host__ __device__ int count() const {
        return scheme == Scheme::Position ? 2 : scheme == Scheme::Multiset ? 6 : 5;
    }
    __host__ __device__ size_t header() const {
        return chunk_header_size + 22 * count() + (tile ? 8 : 0) + (sliced_velocities ? 4 * (count() - 2) : 0);
    }
    __host__ __device__ size_t bytes() const {
        size_t nbytes = header() + streams[0].blocks * (tile ? 6ull : 4ull) + 9ull * exception_count;
        for (int i = 0; i < count(); ++i)
            nbytes += streams[i].bytes();
        return nbytes;
    }
};

__device__ void write_stream_header(Writer &file, const DeviceStream &stream, uint8_t id,
                         uint8_t width, uint32_t count, bool sliced = false) {
    put(file, id);
    put(file, width);
    put(file, static_cast<uint64_t>(count));
    put(file, static_cast<uint32_t>(stream.blocks));
    put(file, static_cast<uint64_t>(stream.words));
    if (sliced)
        put(file, static_cast<uint32_t>(stream.codes));
}

__device__ void record_header(uint8_t *dst, const Record &chunk) {
    Writer writer{dst};
    const PositionParams &position = chunk.position;
    const VelocityParams &velocity = chunk.velocity;
    const bool has_velocity = chunk.scheme != Scheme::Position;
    const bool multiset = chunk.scheme == Scheme::Multiset;
    const uint32_t residual_count = multiset ? chunk.segments : chunk.n;
    const uint8_t gap_width = velocity.key_bits <= 32 ? 4 : 8;

    put(writer, chunk.n);
    put(writer, chunk.runs);
    put(writer, chunk.segments);
    put(writer, static_cast<uint8_t>(chunk.scheme));
    put<uint8_t>(writer, position.bits + velocity.key_bits <= 32 ? 4 : 8);
    put(writer, position.bits);
    put(writer, velocity.key_bits);
    put(writer, velocity.shift);
    put(writer, velocity.bits);
    put<uint8_t>(writer, chunk.tile ? 1 : 0);
    const uint8_t tokens = (chunk.streams[0].token ? token_cell : 0) | (chunk.streams[1].token ? token_count : 0) |
                           (chunk.streams[5].token ? token_gap : 0);
    put<uint8_t>(writer, (chunk.sliced_velocities ? sliced_velocity_flag : 0) | (tokens ? token_stream_flag : 0));
    put(writer, chunk.tile);

    for (float lo : position.lo)
        put_float(writer, lo);
    for (float step : position.step)
        put_float(writer, step);
    for (float step : velocity.step)
        put_float(writer, step);
    for (float bound : position.bound)
        put_float(writer, bound);
    for (float bound : velocity.bound)
        put_float(writer, bound);
    for (int32_t offset : velocity.offset)
        put(writer, static_cast<uint32_t>(offset));
    for (uint32_t limit : position.cmax)
        put(writer, limit);
    for (int i = 0; i < 3; ++i)
        put<uint32_t>(writer, 0); // Cell bases.
    put(writer, static_cast<uint32_t>(chunk.exception_count));
    put<uint8_t>(writer, multiset ? 6 : (has_velocity ? 5 : 2));
    if (tokens)
        put(writer, tokens);
    while (writer.p < dst + chunk_header_size)
        writer.push_back(0);

    write_stream_header(writer, chunk.streams[0], 0, 8, chunk.runs, chunk.tile != 0);
    write_stream_header(writer, chunk.streams[1], 1, 4, chunk.runs, chunk.tile != 0);
    if (has_velocity) {
        for (uint8_t axis = 0; axis < 3; ++axis)
            write_stream_header(writer, chunk.streams[axis + 2], axis + 2, 4, residual_count, chunk.sliced_velocities);
    }
    if (multiset)
        write_stream_header(writer, chunk.streams[5], 5, gap_width, chunk.n - chunk.segments, chunk.sliced_velocities);

}

// Assemble a complete chunk on the device. Only the finished record and
// the final directory cross the host boundary.
__global__ void pack_record(Record chunk, uint8_t *dst, uint8_t *directory, uint32_t index, uint64_t start) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = gridDim.x * blockDim.x;
    if (tid == 0) {
        record_header(dst, chunk);
        Writer entry{directory + file_header_size + index * entry_size};
        put(entry, start);
        put<uint64_t>(entry, chunk.bytes());
        put(entry, chunk.n);
    }
    dst += chunk.header();
    for (int i = 0; i < chunk.count(); ++i) {
        const auto &s = chunk.streams[i];
        for (size_t j = tid; j < s.bytes(); j += stride)
            dst[j] = s.data[j];
        dst += s.bytes();
    }
    const uint32_t blocks = chunk.streams[0].blocks;
    for (size_t j = tid; j < blocks; j += stride) {
        Writer total{dst + 4 * j};
        put(total, chunk.totals[j]);
        if (chunk.tile) {
            Writer run{dst + 4 * blocks + 2 * j};
            put(run, chunk.tile_runs[j]);
        }
    }
    dst += blocks * (chunk.tile ? 6 : 4);
    for (size_t j = tid; j < chunk.exception_count; j += stride) {
        Writer out{dst + 9 * j};
        const auto &e = chunk.exceptions[j];
        put(out, e.row);
        put(out, e.field);
        put_float(out, e.value);
    }
}

inline void append_record(std::vector<uint8_t> &file, uint8_t *directory, uint32_t index, const Chunk &c) {
    Record r{c.position, c.velocity, c.scheme, c.n, c.runs, c.segments, c.tile, c.exception_count,
             c.sliced_velocities, {}, c.device_totals->get(), c.tile ? c.device_runs->get() : nullptr,
             c.device_exceptions ? c.device_exceptions->get() : nullptr};
    const Stream *streams[] = {&c.cells, &c.counts, &c.residuals[0], &c.residuals[1], &c.residuals[2], &c.gaps};
    for (int i = 0; i < r.count(); ++i) {
        const auto &s = *streams[i];
        r.streams[i] = {s.encoded ? reinterpret_cast<const uint8_t *>(s.encoded->get()) + s.padding() : nullptr,
                        s.device_codes, s.device_sizes, s.word_count, s.token};
    }
    const size_t bytes = r.bytes(), start = file.size();
    if (bytes > file.max_size() - start)
        throw std::length_error("HPZ file is too large");
    DeviceBuffer<uint8_t> packed(bytes);
    pack_record<<<std::min<size_t>(65535, (bytes + 255) / 256), 256, 0, cuda_stream()>>>(
        r, packed.get(), directory, index, start);
    cuda_check(cudaGetLastError());
    file.resize(start + bytes);
    packed.download(file.data() + start, bytes);
}

} // namespace hpz::detail
