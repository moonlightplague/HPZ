#include "internal.hpp"

#ifdef HPZ_LIBDEFLATE_CRC32
#ifdef HPZ_LIBDEFLATE_RUNTIME
#include <cstddef>
#include <cstdint>
extern "C" uint32_t libdeflate_crc32(uint32_t crc, const void *buffer, size_t len);
#else
#include <libdeflate.h>
#endif
#else
#include <zlib.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace hpz::detail {
namespace {

constexpr size_t file_header_size = 64;
constexpr size_t entry_size = 24;
constexpr size_t chunk_header_size = 128;
constexpr uint8_t magic[] = {'H', 'P', 'Z', 1};
constexpr uint16_t positions_flag = 1;
constexpr uint16_t domain_flag = 2;
constexpr uint8_t sliced_velocity_flag = 1;
constexpr uint8_t token_stream_flag = 2;
constexpr uint8_t token_cell = 1u << 0;
constexpr uint8_t token_count = 1u << 1;
constexpr uint8_t token_gap = 1u << 5;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "HPZ requires IEEE-754 float32");

[[noreturn]] void invalid(const char *reason) {
    throw std::runtime_error(std::string("Invalid HPZ file: ") + reason);
}

uint32_t checksum(const uint8_t *data, size_t size) {
#ifdef HPZ_LIBDEFLATE_CRC32
    return libdeflate_crc32(0, data, size);
#else
    return static_cast<uint32_t>(crc32_z(0, data, size));
#endif
}

template<class UInt>
void put(std::vector<uint8_t> &bytes, UInt value) {
    static_assert(std::is_unsigned_v<UInt>);
    for (size_t i = 0; i < sizeof(UInt); ++i) {
        bytes.push_back(static_cast<uint8_t>(value));
        value >>= 8;
    }
}

template<class Float>
void put_float(std::vector<uint8_t> &bytes, Float value) {
    std::conditional_t<sizeof(Float) == 4, uint32_t, uint64_t> bits;
    std::memcpy(&bits, &value, sizeof(value));
    put(bytes, bits);
}

class Reader {
public:
    Reader(const uint8_t *data, size_t size) : data_(data), remaining_(size) {}

    const uint8_t *take(size_t count) {
        if (count > remaining_)
            invalid("truncated record");
        const uint8_t *result = data_;
        data_ += count;
        remaining_ -= count;
        return result;
    }

    template<class UInt>
    UInt get() {
        static_assert(std::is_unsigned_v<UInt>);
        const uint8_t *bytes = take(sizeof(UInt));
        UInt value = 0;
        for (size_t i = 0; i < sizeof(UInt); ++i)
            value |= static_cast<UInt>(bytes[i]) << (8 * i);
        return value;
    }

    float f32() {
        const uint32_t bits = get<uint32_t>();
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    size_t remaining() const { return remaining_; }

private:
    const uint8_t *data_;
    size_t remaining_;
};

void write_stream_header(std::vector<uint8_t> &file, const Stream &stream, uint8_t id,
                         uint8_t width, uint32_t count, bool sliced = false) {
    put(file, id);
    put(file, width);
    put(file, static_cast<uint64_t>(count));
    put(file, static_cast<uint32_t>(stream.size_count()));
    put(file, static_cast<uint64_t>(stream.word_count));
    if (sliced)
        put(file, static_cast<uint32_t>(stream.code_count()));
}

struct StreamHeader {
    uint32_t blocks, codes;
    uint64_t words;
    bool token;
};

StreamHeader read_stream_header(Reader &reader, uint8_t id, uint8_t width, uint32_t count,
                                uint32_t min_compact_blocks = 0, uint32_t max_compact_blocks = 0,
                                uint32_t tables = 0) {
    const bool compact = min_compact_blocks != 0;
    const uint32_t minimum = compact ? min_compact_blocks : superblocks(count);
    const uint32_t maximum = max_compact_blocks ? max_compact_blocks : minimum;
    if (reader.get<uint8_t>() != id || reader.get<uint8_t>() != width || reader.get<uint64_t>() != count)
        invalid("stream table");
    const uint32_t blocks = reader.get<uint32_t>();
    if (blocks < minimum || blocks > maximum)
        invalid("stream superblock count");
    const uint64_t words = reader.get<uint64_t>();
    const uint32_t word_limit = superblock * (8 * width + (tables ? token_code_bits : 0)) / 32;
    if (words > uint64_t(blocks) * word_limit)
        invalid("payload word count");
    if (tables) {
        const uint32_t bytes = tables * token_symbols;
        if (compact && reader.get<uint32_t>() != bytes)
            invalid("token table size");
        return {blocks, bytes, words, true};
    }
    const uint32_t max_codes = blocks * codes_per_superblock;
    const uint32_t codes = compact ? reader.get<uint32_t>() : max_codes;
    if (codes > max_codes || (compact && codes < (count + warp_size - 1) / warp_size))
        invalid("stream code count");
    return {blocks, codes, words, false};
}

template<class T>
void write_words(std::vector<uint8_t> &file, const std::vector<T> &words) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (!words.empty()) {
        const auto *bytes = reinterpret_cast<const uint8_t *>(words.data());
        file.insert(file.end(), bytes, bytes + words.size() * sizeof(T));
    }
#else
    for (T word : words)
        put(file, word);
#endif
}

template<class T>
std::vector<T> read_words(Reader &reader, size_t count) {
    if (count > reader.remaining() / sizeof(T))
        invalid("truncated stream");
    std::vector<T> words(count);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (count)
        std::memcpy(words.data(), reader.take(count * sizeof(T)), count * sizeof(T));
#else
    for (T &word : words)
        word = reader.get<T>();
#endif
    return words;
}

void write_stream(std::vector<uint8_t> &file, const Stream &stream) {
    if (stream.device_sizes) {
        const size_t offset = file.size();
        file.resize(offset + stream_bytes(stream));
        stream.encoded->download_bytes(file.data() + offset, stream.padding(), stream_bytes(stream));
        return;
    }
    write_words(file, stream.codes);
    write_words(file, stream.sizes);
    if (stream.word_count) {
        const size_t offset = file.size();
        file.resize(offset + stream.word_count * sizeof(uint32_t));
        stream.encoded->download(file.data() + offset, stream.word_count);
    }
}

Stream read_stream(Reader &reader, StreamHeader header, uint32_t max_words) {
    Stream stream;
    stream.token = header.token;
    if (header.token)
        max_words += superblock * token_code_bits / 32;
    stream.codes = read_words<uint8_t>(reader, header.codes);
    stream.sizes = read_words<uint16_t>(reader, header.blocks);
    uint64_t total = 0;
    for (uint16_t size : stream.sizes) {
        if (size > max_words)
            invalid("superblock size");
        total += size;
    }
    if (total != header.words)
        invalid("stream size");
    if (header.words > reader.remaining() / sizeof(uint32_t))
        invalid("truncated stream");
    stream.word_count = header.words;
    stream.file_words = reader.take(header.words * sizeof(uint32_t));
    return stream;
}

} // namespace

std::vector<uint8_t> begin_file(const Options &options, uint64_t n, uint32_t chunks) {
    std::vector<uint8_t> file(std::begin(magic), std::end(magic));
    put<uint16_t>(file, 1);
    put<uint16_t>(file, (options.positions_only ? positions_flag : 0) | (options.domain ? domain_flag : 0));
    put(file, n);
    put(file, chunks);
    put(file, static_cast<uint8_t>(options.eb_mode));
    put<uint8_t>(file, 1); // Hilbert velocity key is the v1 default.
    put<uint16_t>(file, 0);
    put_float(file, options.eps_pos);
    put_float(file, options.eps_vel);
    file.resize(file_header_size + size_t(chunks) * entry_size);
    return file;
}

void PendingChunkCrc::start(const uint8_t *payload, size_t length, size_t crc_offset) {
    offset_ = crc_offset;
    crc_ = std::async(std::launch::async | std::launch::deferred, checksum, payload, length);
}

void PendingChunkCrc::finish(std::vector<uint8_t> &file) {
    if (!crc_.valid())
        return;
    uint32_t crc = crc_.get();
    for (size_t byte = 0; byte < sizeof(crc); ++byte) {
        file[offset_ + byte] = static_cast<uint8_t>(crc);
        crc >>= 8;
    }
}

void append_chunk(std::vector<uint8_t> &file, uint32_t index, uint32_t chunks, const Chunk &chunk,
                  PendingChunkCrc *pending_crc) {
    const size_t start = file.size();
    const PositionParams &position = chunk.position;
    const VelocityParams &velocity = chunk.velocity;
    const bool has_velocity = chunk.scheme != Scheme::Position;
    const bool multiset = chunk.scheme == Scheme::Multiset;
    const uint32_t residual_count = multiset ? chunk.segments : chunk.n;
    const uint8_t gap_width = velocity.key_bits <= 32 ? 4 : 8;

    put(file, chunk.n);
    put(file, chunk.runs);
    put(file, chunk.segments);
    put(file, static_cast<uint8_t>(chunk.scheme));
    put<uint8_t>(file, position.bits + velocity.key_bits <= 32 ? 4 : 8);
    put(file, position.bits);
    put(file, velocity.key_bits);
    put(file, velocity.shift);
    put(file, velocity.bits);
    put<uint8_t>(file, chunk.tile ? 1 : 0);
    const uint8_t tokens = (chunk.cells.token ? token_cell : 0) | (chunk.counts.token ? token_count : 0) |
                           (chunk.gaps.token ? token_gap : 0);
    put<uint8_t>(file, (chunk.sliced_velocities ? sliced_velocity_flag : 0) | (tokens ? token_stream_flag : 0));
    put(file, chunk.tile);

    for (float lo : position.lo)
        put_float(file, lo);
    for (float step : position.step)
        put_float(file, step);
    for (float step : velocity.step)
        put_float(file, step);
    for (float bound : position.bound)
        put_float(file, bound);
    for (float bound : velocity.bound)
        put_float(file, bound);
    for (int32_t offset : velocity.offset)
        put(file, static_cast<uint32_t>(offset));
    for (uint32_t limit : position.cmax)
        put(file, limit);
    for (int i = 0; i < 3; ++i)
        put<uint32_t>(file, 0); // Cell bases.
    put(file, static_cast<uint32_t>(chunk.exceptions.size()));
    put<uint8_t>(file, multiset ? 6 : (has_velocity ? 5 : 2));
    if (tokens)
        put(file, tokens);
    file.resize(start + chunk_header_size);

    write_stream_header(file, chunk.cells, 0, 8, chunk.runs, chunk.tile != 0);
    write_stream_header(file, chunk.counts, 1, 4, chunk.runs, chunk.tile != 0);
    if (has_velocity) {
        for (uint8_t axis = 0; axis < 3; ++axis)
            write_stream_header(file, chunk.residuals[axis], axis + 2, 4, residual_count, chunk.sliced_velocities);
    }
    if (multiset)
        write_stream_header(file, chunk.gaps, 5, gap_width, chunk.n - chunk.segments, chunk.sliced_velocities);

    // Estimate the final size from the first chunk before downloading its
    // payload. Fall back to geometric growth for uneven chunks.
    size_t bytes = stream_bytes(chunk.cells) + stream_bytes(chunk.counts) + stream_bytes(chunk.gaps) +
                   chunk.totals.size() * 4 + chunk.tile_runs.size() * 2 + chunk.exceptions.size() * 9;
    for (const Stream &stream : chunk.residuals)
        bytes += stream_bytes(stream);
    if (bytes > file.max_size() - file.size())
        throw std::length_error("HPZ file is too large");
    const size_t chunk_bytes = file.size() - start + bytes;
    if (index == 0 && chunks > 1 && chunk_bytes <= (file.max_size() - start) / chunks) {
        try {
            file.reserve(start + chunks * chunk_bytes);
        } catch (const std::bad_alloc &) {
            // An unusually large first chunk can overestimate the file size.
        }
    }
    if (bytes > file.capacity() - file.size())
        file.reserve(std::max(file.size() + bytes, std::min(file.max_size(), 2 * file.capacity())));

    write_stream(file, chunk.cells);
    write_stream(file, chunk.counts);
    if (has_velocity) {
        for (const Stream &stream : chunk.residuals)
            write_stream(file, stream);
    }
    if (multiset)
        write_stream(file, chunk.gaps);
    write_words(file, chunk.totals);
    write_words(file, chunk.tile_runs);
    for (const Exception &exception : chunk.exceptions) {
        put(file, exception.row);
        put(file, exception.field);
        put_float(file, exception.value);
    }

    const size_t length = file.size() - start;
    std::vector<uint8_t> entry;
    put(entry, static_cast<uint64_t>(start));
    put(entry, static_cast<uint64_t>(length));
    put(entry, chunk.n);
    const size_t entry_offset = file_header_size + size_t(index) * entry_size;
    const size_t crc_offset = entry_offset + entry.size();
    put(entry, pending_crc ? uint32_t{} : checksum(file.data() + start, length));
    std::copy(entry.begin(), entry.end(), file.begin() + entry_offset);
    if (pending_crc)
        pending_crc->start(file.data() + start, length, crc_offset);
}

Directory read_directory(const uint8_t *buf, size_t len) {
    if (!buf || len < file_header_size)
        invalid("missing file header");
    Reader reader(buf, len);
    if (std::memcmp(reader.take(sizeof(magic)), magic, sizeof(magic)) != 0 ||
        reader.get<uint16_t>() != 1)
        invalid("magic or version");
    const uint16_t flags = reader.get<uint16_t>();
    if (flags & ~(positions_flag | domain_flag))
        invalid("unsupported flags");

    Directory result{reader.get<uint64_t>(), bool(flags & positions_flag), {}};
    const uint32_t chunks = reader.get<uint32_t>();
    const uint8_t mode = reader.get<uint8_t>();
    const uint8_t velocity_key = reader.get<uint8_t>();
    if (mode > static_cast<uint8_t>(EbMode::RelMin) || velocity_key > 1 ||
        (!result.positions_only && velocity_key != 1))
        invalid("error mode or velocity key");
    reader.take(file_header_size - 22);
    if (chunks > reader.remaining() / entry_size)
        invalid("chunk directory length");

    size_t offset = file_header_size + size_t(chunks) * entry_size;
    uint64_t total = 0;
    result.chunks.reserve(chunks);
    for (uint32_t i = 0; i < chunks; ++i) {
        const uint64_t start = reader.get<uint64_t>();
        const uint64_t bytes = reader.get<uint64_t>();
        const uint32_t n = reader.get<uint32_t>();
        const uint32_t crc = reader.get<uint32_t>();
        if (start != offset || bytes < chunk_header_size || bytes > len - offset ||
            n == 0 || n > max_chunk || n > result.particles - total)
            invalid("chunk directory entry");
        result.chunks.push_back({offset, static_cast<size_t>(bytes), n, crc});
        offset += bytes;
        total += n;
    }
    if (total != result.particles || offset != len)
        invalid("file size or particle count");
    return result;
}

Chunk read_chunk(const uint8_t *buf, const ChunkEntry &entry, bool positions_only) {
    const uint8_t *data = buf + entry.offset;
    if (checksum(data, entry.bytes) != entry.crc)
        invalid("chunk CRC32 mismatch");

    Reader reader(data, entry.bytes);
    Chunk chunk;
    chunk.n = reader.get<uint32_t>();
    chunk.runs = reader.get<uint32_t>();
    chunk.segments = reader.get<uint32_t>();
    chunk.scheme = static_cast<Scheme>(reader.get<uint8_t>());
    const bool multiset = chunk.scheme == Scheme::Multiset;
    const bool lorenzo = chunk.scheme == Scheme::Lorenzo;
    if (chunk.n != entry.n || !chunk.runs || chunk.runs > chunk.n ||
        (positions_only ? chunk.scheme != Scheme::Position : !(multiset || lorenzo)) ||
        (multiset ? (chunk.segments < superblocks(chunk.n) || chunk.segments > chunk.n) : chunk.segments != 0))
        invalid("chunk counts or scheme");

    PositionParams &position = chunk.position;
    VelocityParams &velocity = chunk.velocity;
    const uint8_t key_bytes = reader.get<uint8_t>();
    position.bits = reader.get<uint8_t>();
    velocity.key_bits = reader.get<uint8_t>();
    velocity.shift = reader.get<uint8_t>();
    velocity.bits = reader.get<uint8_t>();
    const int key_bits = position.bits + velocity.key_bits;
    const uint8_t mode = reader.get<uint8_t>();
    if (position.bits == 0 || position.bits > 63 || key_bits > 64 ||
        key_bytes != (key_bits <= 32 ? 4 : 8) || mode > 1)
        invalid("key layout or mode");
    if (positions_only ? (velocity.bits || velocity.key_bits || velocity.shift) :
        (velocity.bits < 1 || velocity.bits > 16 ||
         velocity.key_bits != std::min(3 * velocity.bits, 64 - position.bits) ||
         velocity.key_bits + velocity.shift != 3 * velocity.bits ||
         multiset != (velocity.shift == 0)))
        invalid("velocity key layout");
    const uint8_t chunk_flags = reader.get<uint8_t>();
    if ((chunk_flags & ~(sliced_velocity_flag | token_stream_flag)) ||
        ((chunk_flags & sliced_velocity_flag) && !multiset))
        invalid("chunk layout flags");
    chunk.sliced_velocities = chunk_flags & sliced_velocity_flag;
    chunk.tile = reader.get<uint32_t>();
    const bool fast = mode == 1;
    if (fast ? !supported_tile(chunk.tile) : chunk.tile != 0)
        invalid("tile size or mode");

    for (float &lo : position.lo)
        lo = reader.f32();
    for (float &step : position.step)
        step = reader.f32();
    for (float &step : velocity.step)
        step = reader.f32();
    for (float &bound : position.bound)
        bound = reader.f32();
    for (float &bound : velocity.bound)
        bound = reader.f32();
    for (int32_t &offset : velocity.offset) {
        const uint32_t bits = reader.get<uint32_t>();
        std::memcpy(&offset, &bits, sizeof(offset));
    }
    for (uint32_t &limit : position.cmax)
        limit = reader.get<uint32_t>();
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(position.lo[axis]) || !std::isfinite(position.step[axis]) ||
            position.step[axis] < 0 || !std::isfinite(position.bound[axis]) ||
            position.bound[axis] < 0 || position.cmax[axis] >= cell_limit ||
            (position.step[axis] == 0 && position.cmax[axis] != 0) ||
            reader.get<uint32_t>() != 0)
            invalid("position grid");
        if (!std::isfinite(velocity.step[axis]) || velocity.step[axis] < 0 ||
            !std::isfinite(velocity.bound[axis]) || velocity.bound[axis] < 0 ||
            velocity.offset[axis] < -32767 || velocity.offset[axis] > 32768)
            invalid("velocity grid");
    }
    const uint32_t fields = positions_only ? 3 : 6;
    const uint32_t exceptions = reader.get<uint32_t>();
    if (exceptions > fields * chunk.n || reader.get<uint8_t>() != (multiset ? 6 : (lorenzo ? 5 : 2)))
        invalid("exception or stream count");
    const bool has_tokens = chunk_flags & token_stream_flag;
    const uint8_t tokens = has_tokens ? reader.get<uint8_t>() : 0;
    const uint8_t allowed_tokens = (fast ? 0 : token_cell | token_count) |
                                   (chunk.sliced_velocities ? token_gap : 0);
    if ((has_tokens && !tokens) || (tokens & ~allowed_tokens) ||
        ((tokens & token_gap) && chunk.n == chunk.segments))
        invalid("token stream mask");
    reader.take(chunk_header_size - 125 - has_tokens);

    const uint32_t tiles = fast ? (chunk.n + chunk.tile - 1) / chunk.tile : 0;
    const uint32_t minimum = fast ? std::max(tiles, superblocks(chunk.runs)) : 0;
    const uint32_t maximum = fast ? std::min(chunk.runs, superblocks(chunk.n)) : 0;
    const auto cell_stream = read_stream_header(reader, 0, 8, chunk.runs, minimum, maximum, tokens & token_cell ? 1 : 0);
    const auto count_stream = read_stream_header(reader, 1, 4, chunk.runs, fast ? cell_stream.blocks : 0,
                                                 0, tokens & token_count ? 1 : 0);
    const uint32_t velocity_blocks = chunk.sliced_velocities ? superblocks(chunk.n) : 0;
    const uint32_t residual_count = multiset ? chunk.segments : chunk.n;
    StreamHeader residuals[3]{};
    if (!positions_only) {
        for (uint8_t axis = 0; axis < 3; ++axis)
            residuals[axis] = read_stream_header(reader, axis + 2, 4, residual_count, velocity_blocks);
    }
    const uint8_t gap_width = velocity.key_bits <= 32 ? 4 : 8;
    const auto gaps = multiset ?
        read_stream_header(reader, 5, gap_width, chunk.n - chunk.segments, velocity_blocks,
                           0, tokens & token_gap ? gap_token_contexts : 0) : StreamHeader{};

    const uint32_t blocks = cell_stream.blocks;
    chunk.cells = read_stream(reader, cell_stream, 2 * superblock);
    chunk.counts = read_stream(reader, count_stream, superblock);
    if (!positions_only) {
        for (int axis = 0; axis < 3; ++axis)
            chunk.residuals[axis] = read_stream(reader, residuals[axis], superblock);
    }
    if (multiset)
        chunk.gaps = read_stream(reader, gaps, superblock * gap_width / 4);

    chunk.totals.reserve(blocks);
    uint64_t total = 0;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint32_t count = reader.get<uint32_t>();
        if (!count || count > chunk.n - total)
            invalid("run superblock particle count");
        total += count;
        chunk.totals.push_back(count);
    }
    if (fast) {
        chunk.tile_runs = read_words<uint16_t>(reader, blocks);
        uint32_t runs = 0, codes = 0, consumed = 0;
        uint32_t remaining = std::min(chunk.n, chunk.tile);
        for (uint32_t i = 0; i < blocks; ++i) {
            const uint32_t count = chunk.tile_runs[i];
            const uint32_t particles = chunk.totals[i];
            if (count == 0 || count > superblock || count > particles || particles > remaining ||
                (particles < remaining && count != superblock))
                invalid("tile run counts");
            runs += count;
            codes += (count + warp_size - 1) / warp_size;
            consumed += particles;
            remaining -= particles;
            if (remaining == 0)
                remaining = std::min(chunk.n - consumed, chunk.tile);
        }
        if (runs != chunk.runs || codes != cell_stream.codes || codes != count_stream.codes)
            invalid("tile stream totals");
    }
    if (total != chunk.n || reader.remaining() != size_t(exceptions) * 9)
        invalid("chunk length or particle count");

    chunk.exceptions.reserve(exceptions);
    for (uint32_t i = 0; i < exceptions; ++i) {
        const Exception exception{reader.get<uint32_t>(), reader.get<uint8_t>(), reader.f32()};
        if (exception.row >= chunk.n || exception.field >= fields || !std::isfinite(exception.value))
            invalid("exception row, field, or value");
        if (!chunk.exceptions.empty()) {
            const Exception &previous = chunk.exceptions.back();
            if (exception.row < previous.row ||
                (exception.row == previous.row && exception.field <= previous.field))
                invalid("exception order");
        }
        chunk.exceptions.push_back(exception);
    }
    return chunk;
}

} // namespace hpz::detail

namespace hpz {

FileInfo inspect(const uint8_t *buf, size_t len) {
    const auto directory = detail::read_directory(buf, len);
    return {directory.particles, static_cast<uint32_t>(directory.chunks.size()), directory.positions_only};
}

} // namespace hpz
