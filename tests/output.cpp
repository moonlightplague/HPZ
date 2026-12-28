#include "../src/internal.hpp"
#include "../src/output_buffer.hpp"

#include <iostream>

// Exercise the archive writer without a GPU so ThreadSanitizer can check
// vector accesses independently of the CUDA driver.
int main() {
    using namespace hpz::detail;
    constexpr uint32_t chunks = 3;
    hpz::Options options;
    options.positions_only = true;
    auto expected = begin_file(options, chunks, chunks);
    auto actual = expected;
    PendingChunkCrc crc;
    OutputPreparation preparation(actual, chunks, true);
    Chunk chunk;
    chunk.n = chunk.runs = 1;
    chunk.position.bits = 1;
    // Only the byte layout matters here. Large host selectors trigger
    // background growth on the second chunk and a short final write.
    chunk.cells.codes.resize(4u << 20, 1);
    for (uint32_t i = 0; i < chunks; ++i) {
        if (i == chunks - 1)
            chunk.cells.codes.resize(32);
        chunk.cells.codes.front() = static_cast<uint8_t>(i);
        append_chunk(expected, i, chunks, chunk);
        preparation.begin(i);
        preparation.ready(chunk);
        append_chunk(actual, i, chunks, chunk, &crc, &preparation);
    }
    if (actual != expected) {
        std::cerr << "Background output preparation changed the archive or its checksums\n";
        return 1;
    }
}
