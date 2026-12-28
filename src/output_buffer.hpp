#pragma once

#include <cstddef>
#include <cstdint>
#include <future>
#include <vector>

namespace hpz::detail {

struct Chunk;

// Prepares host storage for the archive while the GPU writes encoded streams.
// The owner must finish preparation before accessing or modifying the archive.
class OutputPreparation {
public:
    OutputPreparation(std::vector<uint8_t> &file, uint32_t chunks, bool sequential)
        : file_(file), chunks_(chunks), sequential_(sequential) {}
    ~OutputPreparation();
    OutputPreparation(const OutputPreparation &) = delete;
    OutputPreparation &operator=(const OutputPreparation &) = delete;

    void begin(uint32_t index);
    void ready(const Chunk &chunk);

    // Install storage for a chunk of exactly `required` bytes. On failure,
    // leave the archive at its original logical size for the normal writer.
    bool finish(size_t required);
    void complete(size_t length) { previous_ = length; }
    size_t start_offset() const { return start_; }

private:
    void start(size_t bytes);
    void discard();

    std::vector<uint8_t> &file_;
    uint32_t chunks_;
    bool sequential_;
    uint32_t index_{};
    size_t start_{};
    size_t previous_{};
    bool started_{};
    bool extended_{};
    std::future<std::vector<uint8_t>> task_;
};

} // namespace hpz::detail
