#pragma once
#include <cstddef>
#include <vector>
#include "hpz.hpp"
#include <cuda_runtime_api.h>

namespace hpz::gpu {

// HPG1 device format, FAST 4096. Both endpoints know the original shape.
// The buffer is 8-byte aligned. Sizes are in bytes. Pointers live on device
// except for the arrays of field pointers and scalar launch parameters.
struct Shape {
    uint64_t n;
    uint32_t fields = 6;  // XYZ or XYZ + VXYZ
    uint32_t chunk = 1u << 25;
};

enum Status : uint32_t {
    success = 0, invalid_input = 1, unsupported_grid = 2, insufficient_space = 3,
    invalid_stream = 4
};

struct Result {
    uint64_t bytes;
    uint32_t status;
    uint32_t token_chunks;
};

// Conservative bound including worst-case verbatim exceptions.
size_t capacity(Shape shape);

// Enqueue work on the current CUDA device. No stream synchronization or CPU
// readback. Pass independent Result buffers for enqueued encode and decode.
// The compressed prefix is relocatable. Only consume results on success.
// Output fields follow HPZ codec order. Use only trusted, intact HPG1 data.
void compress_async(const Fields &input, Shape shape, double relative_error,
                    uint8_t *archive, size_t capacity, Result *result,
                    cudaStream_t stream = nullptr, Entropy entropy = Entropy::Token);
void decompress_async(const uint8_t *archive, size_t capacity, Shape shape,
                      float *const output[], Result *result, cudaStream_t stream = nullptr);

struct HostArchive {
    std::vector<uint8_t> bytes;
    Shape shape;
    bool cpu_extrema;
};

// Compress host fields into HPG1 on the selected device. A smaller optional
// budget limits staging and scratch space. The returned shape can have a
// smaller chunk than requested if needed to fit the available memory.
HostArchive compress_host(const Fields &input, Shape shape, double relative_error,
                          int device = 0, Entropy entropy = Entropy::Token,
                          size_t device_budget = SIZE_MAX);

} // namespace hpz::gpu
