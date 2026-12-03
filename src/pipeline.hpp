#pragma once

#include "cuda_util.cuh"

#include <algorithm>
#include <future>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace hpz::detail {

// A slot owns one CUDA stream and one pinned staging area. Retire slots in file
// order to keep host buffering bounded even when chunks finish out of order.
template<class Work, class Consume>
void process_chunks(size_t count, int concurrency, int device, Work work, Consume consume) {
    using Result = std::invoke_result_t<Work, size_t>;
    const size_t slots = std::min<size_t>(count, concurrency);
    if (slots == 0)
        return;
    if (slots == 1) {
        ExecutionStream stream;
        const StreamBinding binding(stream);
        for (size_t i = 0; i < count; ++i) {
            if constexpr (std::is_void_v<Result>)
                work(i);
            else
                consume(i, work(i));
        }
        return;
    }

    std::vector<std::unique_ptr<ExecutionStream>> streams;
    streams.reserve(slots);
    for (size_t slot = 0; slot < slots; ++slot)
        streams.push_back(std::make_unique<ExecutionStream>(true));
    std::vector<std::future<Result>> pending(slots);
    auto submit = [&](size_t index) {
        const size_t slot = index % slots;
        pending[slot] = std::async(std::launch::async, [&, slot, index] {
            const DeviceGuard guard(device);
            const StreamBinding binding(*streams[slot]);
            return work(index);
        });
    };

    for (size_t i = 0; i < slots; ++i)
        submit(i);
    for (size_t i = 0; i < count; ++i) {
        if constexpr (std::is_void_v<Result>) {
            pending[i % slots].get();
            if (i + slots < count)
                submit(i + slots);
        } else {
            auto result = pending[i % slots].get();
            if (i + slots < count)
                submit(i + slots);
            consume(i, std::move(result));
        }
    }
}

template<class Work>
auto with_allocation_retry(int streams, Work work) {
    try {
        return work(streams);
    } catch (const CudaError &error) {
        if (streams == 1 || error.code != cudaErrorMemoryAllocation)
            throw;
        return work(1);
    }
}

} // namespace hpz::detail
