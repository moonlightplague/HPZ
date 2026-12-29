#pragma once
#include <cfloat>
#include <thrust/iterator/counting_iterator.h>
#include "gpu_huffman.cuh"
#include "gpu_format.cuh"

namespace hpz::hpg_detail::resident {

// All temporary allocations and frees are ordered on the caller's stream.
// The host never needs the results of a scan to size its next launch.
template<class T>
struct Temp {
    T *p = nullptr;
    cudaStream_t stream;
    Temp(size_t count, cudaStream_t s) : stream(s) {
        if (count) cuda_check(cudaMallocAsync(&p, count * sizeof(T), stream));
    }
    ~Temp() { if (p) cudaFreeAsync(p, stream); }
    Temp(const Temp &) = delete;
    Temp &operator=(const Temp &) = delete;
};

template<class T, class Input, class Add>
void prefix(Input input, T *out, int n, Add add, cudaStream_t stream) {
    cuda_check(cudaMemsetAsync(out, 0, sizeof(T), stream));
    size_t bytes = 0;
    auto scan = [&](void *scratch) {
        cuda_check(cub::DeviceScan::InclusiveScan(scratch, bytes, input, out+1, add, n, stream));
    };
    scan(nullptr);
    Temp<uint8_t> temp(bytes, stream);
    scan(temp.p);
}

template<class T>
struct Add {
    __host__ __device__ T operator()(T a, T b) const { return a + b; }
};

__device__ inline VelocityParams full_velocity(VelocityParams v) {
    v.key_bits += v.shift;
    v.shift = 0;
    return v;
}

constexpr int block_size = 256;
inline int grid_for(uint32_t n) { return (n + block_size - 1) / block_size; }

} // namespace hpz::hpg_detail::resident
