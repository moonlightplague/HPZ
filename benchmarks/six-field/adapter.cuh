#include "velocity.cuh"

// The serialized archive concatenates two device spans. The first contains
// the wrapper header, any XNG2 header and sizes, then the velocity stream.
// The second is the native GPZ archive or XNG2 position payload.
struct Header {
    uint64_t rows, first_bytes;
    double sy, sz;
    Steps steps;
    uint32_t gpz;
};

struct Package {
    hpz::DeviceArchive first{}, second{};
    size_t size() const { return first.size + second.size; }
    Bytes download() const {
        Bytes file(size());
        check(cudaMemcpy(file.data(), first.data, first.size, cudaMemcpyDeviceToHost));
        if (second.size)
            check(cudaMemcpy(file.data() + first.size, second.data, second.size, cudaMemcpyDeviceToHost));
        return file;
    }
};

template<bool Inverse>
__global__ void scale(float *p, size_t n, double sy, double sz) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        p[n+i] = Inverse ? p[n+i] * sy : p[n+i] / sy;
        p[2*n+i] = Inverse ? p[2*n+i] * sz : p[2*n+i] / sz;
    }
}

__global__ void narrow(const uint32_t *sizes, uint16_t *table, int blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < blocks) table[i] = sizes[i];
}

__global__ void widen(const uint16_t *table, uint64_t *sizes, int blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= blocks) sizes[i] = i < blocks ? table[i] : 0;
}

struct Adapter {
    size_t n;
    bool gp;
    int blocks = (n + 1023) / 1024;
    int groups = 3 * ((n + 31) / 32);
    dim3 grid{unsigned((n + 255) / 256), 3};
    DeviceBuffer<uint16_t> order{n};
    DeviceBuffer<uint32_t> offsets{size_t(groups + 1)}, range{12};
    DeviceBuffer<uint8_t> scratch{gp ? 16 * n : 0};
    xnyg::DevBufs xny;
    size_t scan_bytes = 0;
    std::unique_ptr<DeviceBuffer<uint8_t>> scan;
    uint8_t *base;
    size_t capacity;
    size_t table_start = sizeof(Header) + sizeof(xnyg::FileHeader);
    size_t codes_start = gp ? sizeof(Header) : table_start + 2 * blocks;
    size_t data_start = (codes_start + groups + 3) & ~size_t(3);

    Adapter(size_t count, bool gpz) : n(count), gp(gpz) {
        auto *ptr = order.get();
        if (gp) {
            check(set_gpz_order(ptr));
            base = scratch.get();
            capacity = 16 * n;
        } else {
            static_assert(xnyg::MAX_BLOCK_BYTES <= UINT16_MAX);
            check(cudaMemcpyToSymbol(xnyg::row_order, &ptr, sizeof(ptr)));
            xny.alloc_compress(blocks, false);
            base = xny.slots;
            capacity = xny.comp_cap;
        }
        check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, offsets.get(), offsets.get(), groups+1));
        scan = std::make_unique<DeviceBuffer<uint8_t>>(scan_bytes);
    }
    ~Adapter() {
        xny.x = xny.y = xny.z = nullptr;
        if (!gp) xny.free_all();
    }
    void scan_widths() {
        widths<<<(groups + 256) / 256, 256>>>(base + codes_start, offsets.get(), groups);
        check(cub::DeviceScan::ExclusiveSum(scan->get(), scan_bytes, offsets.get(), offsets.get(), groups+1));
    }

    Package encode(float *p, double target, int segment) {
        using namespace hpz::detail;
        auto ext = measure_extent(fields(p, n, true), 1u << 25, 0, 6, range.get());
        auto bounds = field_bounds(ext, 0, hpz::EbMode::Rel, target);
        auto vel = field_bounds(ext, 3, hpz::EbMode::Rel, target);
        Header h{n, 0, bounds[1]/bounds[0], bounds[2]/bounds[0], {}, unsigned(gp)};
        for (int a = 0; a < 3; ++a)
            h.steps.value[a] = quantization_step(vel[a], ext.lo[a+3], ext.hi[a+3]);
        scale<false><<<grid.x, 256>>>(p, n, h.sy, h.sz);
        // Reserve a small float32 rounding margin for GPZ's quantization
        // and reconstruction. XnYGZip performs its own exception checks.
        float eps = round_bound(bounds[0] * (gp ? 1 - 1.5e-7 / target : 1));
        hpz::DeviceArchive xyz;
        if (gp) {
            CudaWarpCompress encoder(CudaConfig(segment, false, 3, n, "abs", eps, eps, 32));
            uint64_t size = 0;
            encoder.compress(p, base, &size, "none");
            if (encoder.getConfig().seg_size != segment || segment > 64 || !size || size > 12*n)
                throw std::runtime_error("Invalid GPZ segment or size");
            xyz = {reinterpret_cast<uint8_t *>(p), size};
        } else {
            xny.x = p;
            xny.y = p+n;
            xny.z = p+2*n;
            xnyg::Config cfg{};
            auto size = xnyg::compress_device(xny, n, blocks, eps, cfg);
            if (size > xny.comp_cap || xnyg::read_and_clear_errors())
                throw std::runtime_error("Invalid XnYGZip result");
            xnyg::FileHeader fh{{'X','N','G','2'}, 2, n, uint32_t(blocks), eps,
                xnyg::quant_scale_of(eps), xnyg::dequant_scale_of(eps), cfg.pack(), 2, size, uint32_t(cfg.fth), 0};
            check(cudaMemcpy(base + sizeof(h), &fh, sizeof(fh), cudaMemcpyHostToDevice));
            narrow<<<(blocks+255)/256,256>>>(xny.sizes, reinterpret_cast<uint16_t *>(base+table_start), blocks);
            xyz = {xny.comp, size};
        }
        auto *codes = base + codes_start;
        check(cudaMemset(codes + groups, 0, data_start - codes_start - groups));
        velocity_encode<false><<<grid,256>>>(p+3*n, n, order.get(), h.steps, codes, nullptr, nullptr);
        scan_widths();
        uint32_t words;
        check(cudaMemcpy(&words, offsets.get()+groups, 4, cudaMemcpyDeviceToHost));
        h.first_bytes = data_start + 4ull * words;
        if (h.first_bytes > capacity) throw std::runtime_error("Velocity payload exceeds workspace");
        check(cudaMemcpy(base, &h, sizeof(h), cudaMemcpyHostToDevice));
        velocity_encode<true><<<grid,256>>>(p+3*n, n, order.get(), h.steps, codes, offsets.get(),
                                            reinterpret_cast<uint32_t *>(base+data_start));
        check(cudaGetLastError());
        return {{base, h.first_bytes}, xyz};
    }

    // Decode using the two serialized spans only. Rebuild both offset tables.
    void decode(const Bytes &file, float *p) {
        Header h;
        std::memcpy(&h, file.data(), sizeof(h));
        if (h.rows != n || h.gpz != gp || h.first_bytes > capacity || h.first_bytes >= file.size())
            throw std::runtime_error("Invalid six-field header");
        check(cudaMemcpy(base, file.data(), h.first_bytes, cudaMemcpyHostToDevice));
        scan_widths();
        velocity_decode<<<grid,256>>>(p+3*n, n, h.steps, base+codes_start, offsets.get(),
                                      reinterpret_cast<const uint32_t *>(base+data_start));
        const size_t size = file.size() - h.first_bytes;
        check(cudaMemcpy(gp ? base : xny.comp, file.data()+h.first_bytes, size, cudaMemcpyHostToDevice));
        if (gp) {
            CudaWarpCompress decoder;
            decoder.decompress(p, p+n, p+2*n, base, "none");
        } else {
            xnyg::FileHeader fh;
            std::memcpy(&fh, file.data()+sizeof(h), sizeof(fh));
            if (fh.n != n || fh.grid != blocks || fh.payload_bytes != size)
                throw std::runtime_error("Invalid XNG2 header");
            widen<<<(blocks+256)/256,256>>>(reinterpret_cast<uint16_t *>(base+table_start), xny.sz64, blocks);
            check(cub::DeviceScan::ExclusiveSum(xny.tmp, xny.tmp_bytes, xny.sz64, xny.offs, blocks+1));
            xny.x = p;
            xny.y = p+n;
            xny.z = p+2*n;
            xnyg::decompress_device(xny, n, blocks, fh.eps);
        }
        scale<true><<<grid.x,256>>>(p, n, h.sy, h.sz);
        check(cudaGetLastError());
    }
};
