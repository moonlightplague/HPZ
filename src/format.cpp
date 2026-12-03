#include "internal.hpp"

#include <zlib.h>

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

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "HPZ requires IEEE-754 float32");

[[noreturn]] void invalid(const char *reason) {
    throw std::runtime_error(std::string("Invalid HPZ file: ") + reason);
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
                         uint8_t width, uint32_t count) {
    put(file, id);
    put(file, width);
    put(file, static_cast<uint64_t>(count));
    put(file, static_cast<uint32_t>(stream.sizes.size()));
    put(file, static_cast<uint64_t>(stream.words.size()));
}

uint64_t read_stream_header(Reader &reader, uint8_t id, uint8_t width, uint32_t count) {
    if (reader.get<uint8_t>() != id || reader.get<uint8_t>() != width ||
        reader.get<uint64_t>() != count || reader.get<uint32_t>() != superblocks(count))
        invalid("stream table");
    const uint64_t words = reader.get<uint64_t>();
    if (words > uint64_t(superblocks(count)) * superblock * width / 4)
        invalid("payload word count");
    return words;
}

void write_stream(std::vector<uint8_t> &file, const Stream &stream) {
    file.insert(file.end(), stream.codes.begin(), stream.codes.end());
    for (uint16_t size : stream.sizes)
        put(file, size);
    for (uint32_t word : stream.words)
        put(file, word);
}

Stream read_stream(Reader &reader, uint32_t blocks, uint64_t words, uint32_t max_words) {
    Stream stream;
    const size_t code_bytes = size_t(blocks) * codes_per_superblock;
    const uint8_t *codes = reader.take(code_bytes);
    stream.codes.assign(codes, codes + code_bytes);
    stream.sizes.reserve(blocks);
    uint64_t total = 0;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint16_t size = reader.get<uint16_t>();
        if (size > max_words)
            invalid("superblock size");
        total += size;
        stream.sizes.push_back(size);
    }
    if (total != words || words > reader.remaining() / 4)
        invalid("stream size");
    stream.words.reserve(words);
    for (uint64_t i = 0; i < words; ++i)
        stream.words.push_back(reader.get<uint32_t>());
    return stream;
}

} // namespace

std::vector<uint8_t> begin_file(const Options &options, uint64_t n, uint32_t chunks) {
    std::vector<uint8_t> file(std::begin(magic), std::end(magic));
    put<uint16_t>(file, 1);
    put<uint16_t>(file, positions_flag | (options.domain ? domain_flag : 0));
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

void append_chunk(std::vector<uint8_t> &file, uint32_t index, const PositionChunk &chunk) {
    const size_t start = file.size();
    const PositionParams &params = chunk.params;
    put(file, chunk.n);
    put(file, chunk.runs);
    put<uint32_t>(file, 0); // Segments.
    put<uint8_t>(file, 0); // POS scheme.
    put<uint8_t>(file, params.bits <= 32 ? 4 : 8);
    put(file, params.bits);
    for (int i = 0; i < 5; ++i)
        put<uint8_t>(file, 0); // Velocity widths, HIGH mode, reserved.
    put<uint32_t>(file, 0); // Tile.

    for (float lo : params.lo)
        put_float(file, lo);
    for (float step : params.step)
        put_float(file, step);
    for (int i = 0; i < 3; ++i)
        put_float(file, 0.0f); // Velocity steps.
    for (float bound : params.bound)
        put_float(file, bound);
    for (int i = 0; i < 6; ++i)
        put<uint32_t>(file, 0); // Velocity bounds and offsets.
    for (uint32_t limit : params.cmax)
        put(file, limit);
    for (int i = 0; i < 3; ++i)
        put<uint32_t>(file, 0); // Cell bases.
    put<uint32_t>(file, 0); // Exceptions.
    put<uint8_t>(file, 2);
    file.resize(start + chunk_header_size);

    write_stream_header(file, chunk.cells, 0, 8, chunk.runs);
    write_stream_header(file, chunk.counts, 1, 4, chunk.runs);
    write_stream(file, chunk.cells);
    write_stream(file, chunk.counts);
    for (uint32_t total : chunk.totals)
        put(file, total);

    const size_t length = file.size() - start;
    std::vector<uint8_t> entry;
    put(entry, static_cast<uint64_t>(start));
    put(entry, static_cast<uint64_t>(length));
    put(entry, chunk.n);
    put(entry, static_cast<uint32_t>(crc32_z(0, file.data() + start, length)));
    std::copy(entry.begin(), entry.end(), file.begin() + file_header_size + size_t(index) * entry_size);
}

Directory read_directory(const uint8_t *buf, size_t len) {
    if (!buf || len < file_header_size)
        invalid("missing file header");
    Reader reader(buf, len);
    if (std::memcmp(reader.take(sizeof(magic)), magic, sizeof(magic)) != 0 ||
        reader.get<uint16_t>() != 1)
        invalid("magic or version");
    const uint16_t flags = reader.get<uint16_t>();
    if (flags != positions_flag && flags != (positions_flag | domain_flag))
        invalid("unsupported flags");

    Directory result{reader.get<uint64_t>(), {}};
    const uint32_t chunks = reader.get<uint32_t>();
    if (reader.get<uint8_t>() > static_cast<uint8_t>(EbMode::RelMin) || reader.get<uint8_t>() > 1)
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

PositionChunk read_chunk(const uint8_t *buf, const ChunkEntry &entry) {
    const uint8_t *data = buf + entry.offset;
    if (crc32_z(0, data, entry.bytes) != entry.crc)
        invalid("chunk CRC32 mismatch");

    Reader reader(data, entry.bytes);
    PositionChunk chunk;
    chunk.n = reader.get<uint32_t>();
    chunk.runs = reader.get<uint32_t>();
    if (chunk.n != entry.n || !chunk.runs || chunk.runs > chunk.n ||
        reader.get<uint32_t>() != 0 || reader.get<uint8_t>() != 0)
        invalid("position chunk header");

    const uint8_t key_bytes = reader.get<uint8_t>();
    chunk.params.bits = reader.get<uint8_t>();
    if (!chunk.params.bits || chunk.params.bits > 63 ||
        key_bytes != (chunk.params.bits <= 32 ? 4 : 8) || reader.get<uint8_t>() ||
        reader.get<uint8_t>() || reader.get<uint8_t>() || reader.get<uint8_t>())
        invalid("key layout or mode");
    reader.take(5); // Reserved byte and tile.
    for (float &lo : chunk.params.lo)
        lo = reader.f32();
    for (float &step : chunk.params.step)
        step = reader.f32();
    reader.take(12); // Velocity steps.
    for (float &bound : chunk.params.bound)
        bound = reader.f32();
    reader.take(24); // Velocity bounds and offsets.
    for (uint32_t &limit : chunk.params.cmax)
        limit = reader.get<uint32_t>();
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(chunk.params.lo[axis]) || !std::isfinite(chunk.params.step[axis]) ||
            !(chunk.params.step[axis] >= 0) || !std::isfinite(chunk.params.bound[axis]) ||
            !(chunk.params.bound[axis] >= 0) || chunk.params.cmax[axis] >= cell_limit ||
            (chunk.params.step[axis] == 0 && chunk.params.cmax[axis] != 0) ||
            reader.get<uint32_t>() != 0)
            invalid("position grid");
    }
    if (reader.get<uint32_t>() != 0 || reader.get<uint8_t>() != 2)
        invalid("exceptions or stream count");
    reader.take(chunk_header_size - 125);

    const uint64_t cell_words = read_stream_header(reader, 0, 8, chunk.runs);
    const uint64_t count_words = read_stream_header(reader, 1, 4, chunk.runs);
    const uint32_t blocks = superblocks(chunk.runs);
    chunk.cells = read_stream(reader, blocks, cell_words, 2 * superblock);
    chunk.counts = read_stream(reader, blocks, count_words, superblock);
    chunk.totals.reserve(blocks);
    uint64_t total = 0;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint32_t count = reader.get<uint32_t>();
        if (!count || count > chunk.n - total)
            invalid("run superblock particle count");
        total += count;
        chunk.totals.push_back(count);
    }
    if (total != chunk.n || reader.remaining())
        invalid("position chunk length or particle count");
    return chunk;
}

} // namespace hpz::detail

namespace hpz {

FileInfo inspect(const uint8_t *buf, size_t len) {
    const auto directory = detail::read_directory(buf, len);
    return {directory.particles, static_cast<uint32_t>(directory.chunks.size())};
}

} // namespace hpz
