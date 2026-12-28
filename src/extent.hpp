#pragma once

#include "hpz/hpz.hpp"

namespace hpz::detail {

struct Extent {
    float lo[6]{}, hi[6]{};
};

Extent measure_host_extent(const Fields &fields, int first, int channels);

} // namespace hpz::detail
