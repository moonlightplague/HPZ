// Included by measure.cu to share the same inputs and decoder checks.
__global__ void scale_axes(float *y, float *z, size_t count, double sy, double sz) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        if (sy == 4 && sz == 4) {
            y[i] *= .25f;
            z[i] *= .25f;
        } else {
            y[i] = float(y[i] / sy);
            z[i] = float(z[i] / sz);
        }
    }
}

__global__ void narrow_sizes(const uint32_t *sizes, uint16_t *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = uint16_t(sizes[i]);
}

struct DeviceTimer final : hpz::detail::DeviceRangeObserver {
    cudaEvent_t start, stop;
    using Clock = std::chrono::steady_clock;
    Clock::time_point wall;
    DeviceTimer() {
        XNYG_CHECK(cudaEventCreate(&start));
        XNYG_CHECK(cudaEventCreate(&stop));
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
        XNYG_CHECK(cudaDeviceSynchronize());
        XNYG_CHECK(cudaEventRecord(start));
        XNYG_CHECK(cudaEventSynchronize(start)); // CPU work starts after this timestamp.
        wall = Clock::now();
    }
    float finish(double &elapsed) {
        if (hpz::detail::device_range_observer)
            throw std::logic_error("No completed device range scan before compression");
        XNYG_CHECK(cudaDeviceSynchronize()); // Include nonblocking worker streams.
        XNYG_CHECK(cudaEventRecord(stop));
        XNYG_CHECK(cudaEventSynchronize(stop));
        elapsed = std::chrono::duration<double, std::milli>(Clock::now() - wall).count();
        float ms;
        XNYG_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

// Give XnYGZip space before the aligned payload for its file header,
// uint16 size table and the single-bound adapter's three inverse scales.
struct XnyDevice {
    xnyg::DevBufs buffers;
    uint8_t *base{};
    size_t prefix = sizeof(Triple) + sizeof(xnyg::FileHeader) + 2ull * blocks;

    void init(float *xyz) {
        buffers.alloc_compress(blocks, false);
        buffers.x = xyz;
        buffers.y = xyz + n;
        buffers.z = xyz + 2 * n;
        XNYG_CHECK(cudaFree(buffers.comp));
        const size_t pad = (prefix + 255) & ~size_t(255);
        XNYG_CHECK(cudaMalloc(&base, pad + buffers.comp_cap + 16));
        buffers.comp = base + pad;
    }
    ~XnyDevice() { release(); }
    void release() {
        if (!base) return;
        buffers.x = buffers.y = buffers.z = nullptr;
        buffers.comp = base;
        buffers.free_all();
        base = nullptr;
    }
    hpz::DeviceArchive encode(float eps, const Triple &post) {
        const xnyg::Config cfg{};
        const auto bytes = xnyg::compress_device(buffers, n, blocks, eps, cfg);
        XNYG_CHECK(cudaGetLastError());
        if (bytes > buffers.comp_cap || xnyg::read_and_clear_errors())
            throw std::runtime_error("XnYGZip encoding failed");
        uint8_t *package = buffers.comp - prefix;
        xnyg::FileHeader header{{'X','N','G','2'}, 2, n, uint32_t(blocks), eps,
            xnyg::quant_scale_of(eps), xnyg::dequant_scale_of(eps), cfg.pack(), 2, bytes, uint32_t(cfg.fth), 0};
        XNYG_CHECK(cudaMemcpy(package, post.data(), sizeof(post), cudaMemcpyHostToDevice));
        XNYG_CHECK(cudaMemcpy(package + sizeof(post), &header, sizeof(header), cudaMemcpyHostToDevice));
        narrow_sizes<<<(blocks + 255) / 256, 256>>>(buffers.sizes,
            reinterpret_cast<uint16_t *>(buffers.comp - 2ull * blocks), blocks);
        XNYG_CHECK(cudaGetLastError());
        return {package, prefix + bytes};
    }
};

Errors check_package(const Columns &input, Columns &scaled, const Triple &ranges, bool gp,
                     int segment, float eps, const std::vector<uint8_t> &file) {
    Triple post{1,1,1}, saved;
    prepare(input, scaled, ranges, post);
    std::memcpy(saved.data(), file.data(), sizeof(saved));
    if (saved != post) throw std::runtime_error("Incorrect inverse scales");
    View p{input[0].data(), post[1] == 1 ? input[1].data() : scaled[1].data(),
                            post[2] == 1 ? input[2].data() : scaled[2].data()};
    const auto first = file.begin() + sizeof(saved);
    if (gp)
        return gpz_errors(input, saved, p, std::vector<uint8_t>(first, file.end()), eps, segment);
    xnyg::Compressed c;
    std::memcpy(&c.fh, &*first, sizeof(c.fh));
    auto sizes = first + sizeof(c.fh);
    if (memcmp(c.fh.magic, "XNG2", 4) || c.fh.version != 2 || c.fh.n != n || c.fh.grid != blocks ||
        c.fh.eps != eps || c.fh.size_entry_bytes != 2 || c.fh.payload_bytes != size_t(file.end() - sizes - 2 * blocks))
        throw std::runtime_error("Invalid device XnYGZip header");
    for (int i = 0; i < blocks; ++i)
        c.sizes.push_back(sizes[2*i] | (unsigned(sizes[2*i + 1]) << 8));
    c.payload.assign(sizes + 2 * blocks, file.end());
    return xny_errors(input, saved, p, c);
}

void run_device(const std::string &codec, const Columns &input, Columns &scaled,
                const Triple &ranges, double target, int segment) {
    using hpz::detail::DeviceBuffer;
    const bool hp = codec == "HPZ-FAST", gp = codec == "GPZ";
    hpz::Options options;
    options.positions_only = true;
    options.local_offsets = std::getenv("XYZ_LOCAL_OFFSETS") != nullptr;
    options.tile = options.local_offsets || std::getenv("XYZ_TILE_4096") ? 4096 : 1024;
    options.eps_pos = target;
    options.entropy = hpz::Entropy::Golomb;
    DeviceBuffer<float> storage(3 * n + 64);
    float *xyz = storage.get() + 64;
    const hpz::Fields device{xyz, xyz + n, xyz + 2*n, nullptr, nullptr, nullptr, n, true};
    const hpz::Fields host{input[0].data(), input[1].data(), input[2].data(), nullptr, nullptr, nullptr, n};
    DeviceBuffer<uint32_t> scratch(12);
    DeviceBuffer<uint8_t> gpz(gp ? 4 * axis_bytes : 0);
    XnyDevice xny;
    if (!hp && !gp) xny.init(xyz);
    hpz::DeviceCompressor encoder;
    DeviceTimer timer;
    std::vector<double> wall, events, baseline, baseline_wall;
    std::vector<uint8_t> file;
    Triple post{1,1,1};
    float eps = 0;
    size_t bytes = 0;
    double first_ms = 0;
    for (int rep = -1; rep < 5; ++rep) {
        // GPZ overwrites its input. Restore the same original data for every codec.
        for (int a = 0; a < 3; ++a)
            XNYG_CHECK(cudaMemcpy(xyz + a * n, input[a].data(), axis_bytes, cudaMemcpyHostToDevice));
        hpz::DeviceArchive package{};
        timer.arm();
        if (hp) {
            package = encoder.compress(device, options);
        } else {
            const auto extent = hpz::detail::measure_device_xyz(device, scratch.get());
            Triple span;
            for (int a = 0; a < 3; ++a) span[a] = double(extent.hi[a]) - extent.lo[a];
            double bound = target * *std::min_element(span.begin(), span.end());
            if (float(span[0]) != float(span[1]) || float(span[0]) != float(span[2])) {
                post = {1, span[1] / span[0], span[2] / span[0]};
                scale_axes<<<(n + 255) / 256, 256>>>(xyz + n, xyz + 2*n, n, post[1], post[2]);
                XNYG_CHECK(cudaGetLastError());
                bound = target * span[0];
            }
            eps = float(bound);
            if (gp) {
                if (eps > bound) eps = std::nextafter(eps, 0.f);
                CudaWarpCompress compressor(CudaConfig(segment, false, 3, n, "abs", eps, eps, 32));
                uint64_t size = 0;
                compressor.compress(xyz, gpz.get(), &size, "none");
                if (compressor.getConfig().seg_size != segment || !size || size > 3 * axis_bytes)
                    throw std::runtime_error("Unexpected GPZ result");
                auto *base = reinterpret_cast<uint8_t *>(xyz) - sizeof(post);
                XNYG_CHECK(cudaMemcpy(base, post.data(), sizeof(post), cudaMemcpyHostToDevice));
                package = {base, size + sizeof(post)};
            } else {
                package = xny.encode(eps, post);
            }
        }
        double ms;
        const float elapsed = timer.finish(ms);
        if (rep < 0) {
            first_ms = elapsed;
            bytes = package.size;
        } else {
            if (bytes != package.size) throw std::runtime_error("Package size changed");
            events.push_back(elapsed);
            wall.push_back(ms);
        }
        if (rep == 4) {
            file.resize(bytes);
            XNYG_CHECK(cudaMemcpy(file.data(), package.data, bytes, cudaMemcpyDeviceToHost));
        }
    }
    xny.release(); // The full-snapshot verifier needs its own device workspace.
    Errors errors;
    if (hp) {
        // The original API returns a host vector. Upload it to reach the
        // identical device endpoint, then verify the two packages byte for byte.
        DeviceBuffer<uint8_t> staged(bytes);
        for (int rep = -1; rep < 5; ++rep) {
            timer.arm();
            const auto old = hpz::compress(device, options);
            if (old.size() != bytes) throw std::runtime_error("HPZ package size mismatch");
            XNYG_CHECK(cudaMemcpy(staged.get(), old.data(), bytes, cudaMemcpyHostToDevice));
            double ms;
            const float elapsed = timer.finish(ms);
            if (rep >= 0) {
                baseline.push_back(elapsed);
                baseline_wall.push_back(ms);
            }
            if (rep == 4 && old != file) throw std::runtime_error("Device archive mismatch");
        }
        std::vector<float> output(3*n);
        float *out[6]{output.data(), output.data() + n, output.data() + 2*n};
        const auto stats = hpz::decompress_with_stats(file.data(), file.size(), host, out, options.streams);
        for (int a = 0; a < 3; ++a) {
            errors.maximum[a] = stats.fields[a].maximum_error;
            errors.sse[a] = stats.fields[a].squared_error_sum;
        }
    } else {
        errors = check_package(input, scaled, ranges, gp, segment, eps, file);
    }
    std::cout << std::setprecision(17) << "{\"codec\":\"" << codec << "\",\"target\":" << target
              << ",\"range_scan_timed\":false,\"points\":" << n << ",\"bytes\":" << bytes << ",\"first_ms\":" << first_ms
              << ",\"event_ms\":"; print_array(events);
    std::cout << ",\"wall_ms\":"; print_array(wall);
    std::cout << ",\"ranges\":"; print_array(ranges);
    std::cout << ",\"max_error\":"; print_array(errors.maximum);
    std::cout << ",\"sse\":"; print_array(errors.sse);
    if (hp) {
        std::cout << ",\"baseline_ms\":"; print_array(baseline);
        std::cout << ",\"baseline_wall_ms\":"; print_array(baseline_wall);
    } else {
        std::cout << ",\"eps\":" << eps << ",\"postscale\":"; print_array(post);
        if (gp) std::cout << ",\"segment\":" << segment;
    }
    std::cout << "}" << std::endl;
}
