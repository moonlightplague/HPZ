#pragma once

#include "cuda_util.cuh"
#include "golomb.cuh"

#include <cub/device/device_scan.cuh>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <type_traits>

namespace hpz::hpg_detail {

struct WordCount {
    __host__ __device__ uint64_t operator()(uint32_t count) const { return count; }
};

} // namespace hpz::hpg_detail
