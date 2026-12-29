#pragma once

#include "codec_stream.cuh"
#include "velocity_quantization.cuh"

namespace hpz::hpg_detail {

template<class Key>
struct KeyStarts {
    const Key *keys;
    int velocity_bits;

    __device__ bool operator()(uint32_t i) const {
        return (keys[i] >> velocity_bits) != (keys[i - 1] >> velocity_bits);
    }
};

struct RunStarts {
    const uint32_t *flags;

    __device__ bool operator()(uint32_t i) const { return (flags[i / 32] >> (i & 31)) & 1u; }
};

constexpr uint32_t max_residual = 2 * (INT16_MAX - INT16_MIN);

} // namespace hpz::hpg_detail
