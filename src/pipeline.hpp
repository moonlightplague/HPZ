#pragma once

#include "cuda_util.cuh"

#include <algorithm>
#include <future>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace hpz::detail {

// A slot owns one CUDA stream and its reusable input buffer. Retire slots in file
// order to keep host buffering bounded even when chunks finish out of order.
template<class Work, class Consume>
void process_chunks(size_t count, int concurrency, int device, Work work, Consume consume,
                    std::unique_ptr<ExecutionStream> first = {}, bool retire_before_reuse = false) {
    using Result = std::invoke_result_t<Work, size_t>;
    const size_t slots = std::min<size_t>(count, concurrency);
    if (slots == 0)
        return;
    if (slots == 1) {
        if (!first)
            first = std::make_unique<ExecutionStream>();
        const StreamBinding binding(*first);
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
    if (first)
        streams.push_back(std::move(first));
    while (streams.size() < slots)
        streams.push_back(std::make_unique<ExecutionStream>());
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
            // A new host upload on this stream could delay the previous
            // chunk's downloads and keep two generations of payloads alive.
            if (!retire_before_reuse && i + slots < count)
                submit(i + slots);
            consume(i, std::move(result));
            if (retire_before_reuse && i + slots < count)
                submit(i + slots);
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
