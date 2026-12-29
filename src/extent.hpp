#pragma once

#include "hpz/hpz.hpp"

namespace hpz::detail {

struct Extent {
    float lo[6]{}, hi[6]{};
};

// Caller supplies twelve device words of scratch on the current device.
Extent measure_device_xyz(const Fields &fields, uint32_t *scratch);

Extent measure_host_extent(const Fields &fields, int first, int channels);

} // namespace hpz::detail
