struct DeviceTimer final : hpz::detail::DeviceRangeObserver {
    cudaEvent_t start, stop;
    using Clock = std::chrono::steady_clock;
    Clock::time_point wall;
    DeviceTimer() {
        hpz::detail::cuda_check(cudaEventCreate(&start));
        hpz::detail::cuda_check(cudaEventCreate(&stop));
    }
    ~DeviceTimer() {
        if (hpz::detail::device_range_observer == this)
            hpz::detail::device_range_observer = nullptr;
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    // HPZ scans inside compress(). The other codecs use the same scan in
    // their adapter. Arm before either call and start only after min/max.
    void arm() {
        if (hpz::detail::device_range_observer)
            throw std::logic_error("Device range timer already armed");
        hpz::detail::device_range_observer = this;
    }
    void range_ready() override {
        hpz::detail::cuda_check(cudaDeviceSynchronize());
        hpz::detail::cuda_check(cudaEventRecord(start));
        hpz::detail::cuda_check(cudaEventSynchronize(start)); // CPU work starts after this timestamp.
        wall = Clock::now();
    }
    float finish(double &elapsed) {
        if (hpz::detail::device_range_observer)
            throw std::logic_error("No completed device range scan before compression");
        hpz::detail::cuda_check(cudaDeviceSynchronize()); // Include nonblocking worker streams.
        hpz::detail::cuda_check(cudaEventRecord(stop));
        hpz::detail::cuda_check(cudaEventSynchronize(stop));
        elapsed = std::chrono::duration<double, std::milli>(Clock::now() - wall).count();
        float ms;
        hpz::detail::cuda_check(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};
