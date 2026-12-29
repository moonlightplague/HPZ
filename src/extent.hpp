#pragma once

#include "hpz/hpz.hpp"

namespace hpz::detail {

struct Extent {
    float lo[6]{}, hi[6]{};
};

// Internal timing hook for the XYZ benchmark. A retry must not restart
// the timer, so the first completed range scan consumes the observer.
struct DeviceRangeObserver {
    virtual void range_ready() = 0;
};
extern thread_local DeviceRangeObserver *device_range_observer;

// Caller supplies twelve device words of scratch on the current device.
Extent measure_device_xyz(const Fields &fields, uint32_t *scratch);

Extent measure_host_extent(const Fields &fields, int first, int channels);

} // namespace hpz::detail
