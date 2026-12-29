// Keep file I/O, setup, and result readback outside the measured interval.
#include <hpz/gpu.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Buffer {
    T *p{};
    explicit Buffer(size_t count) { check(cudaMalloc(&p,sizeof(T)*count)); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cudaFree(p); }
};
struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
};
double median(std::vector<double> x) {
    std::sort(x.begin(),x.end());
    return .5 * (x[(x.size()-1)/2] + x[x.size()/2]);
}
} // namespace

int main(int argc, char **argv) try {
    if (argc < 3 || argc > 7)
        throw std::invalid_argument("usage: hpz_gpu_bench DIR REL [3|6] [REPEATS] [N_OR_0] [DECODED_F32]");
    const std::filesystem::path dir(argv[1]);
    const double rel = std::stod(argv[2]);
    const int fields = argc>3 ? std::stoi(argv[3]) : 6;
    const int repeats = argc>4 ? std::stoi(argv[4]) : 7;
    const uint64_t limit = argc>5 ? std::stoull(argv[5]) : 0;
    const char *names[]={"xx.f32","yy.f32","zz.f32","vx.f32","vy.f32","vz.f32"};
    const auto bytes = std::filesystem::file_size(dir/names[0]);
    const uint64_t n = limit ? limit : bytes/4;
    if (repeats<1 || (fields!=3 && fields!=6) || bytes%4 || n>bytes/4)
        throw std::invalid_argument("invalid fields, repeat count or input size");
    const hpz::gpu::Shape shape{n,uint32_t(fields)};
    size_t cap = hpz::gpu::capacity(shape);
    // A caller with a prior size estimate can supply a smaller output buffer.
    if (const auto *limit_bytes = std::getenv("HPG_ARCHIVE_CAP"))
        cap = std::min<size_t>(cap, std::stoull(limit_bytes));
    const size_t stride = (n + 3) & ~size_t(3);
    const size_t elements = fields*n;
    Stream st;
    Buffer<float> src(fields*stride), dst(fields*stride);
    Buffer<uint8_t> archive(cap);
    Buffer<hpz::gpu::Result> results(2);
    std::vector<float> column(n);
    float *out[6]{};
    hpz::Fields in{src.p,src.p+stride,src.p+2*stride,nullptr,nullptr,nullptr,n};
    if (fields==6) { in.vx=src.p+3*stride; in.vy=src.p+4*stride; in.vz=src.p+5*stride; }
    for (int j=0;j<fields;++j) {
        const auto path = dir/names[j];
        std::ifstream file(path,std::ios::binary);
        if (std::filesystem::file_size(path)!=bytes ||
            !file.read(reinterpret_cast<char *>(column.data()), n*4))
            throw std::runtime_error("cannot read input field");
        check(cudaMemcpy(src.p+j*stride,column.data(),n*4,cudaMemcpyHostToDevice));
        out[j] = dst.p+j*stride;
    }
    check(cudaDeviceSynchronize());
    std::vector<double> enc,dec;
    hpz::gpu::Result stats[2]{};
    auto now_us = [] {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };
    long long begin=0, finish=0;
    for (int i=-2; i<repeats; ++i) {
        if (!i) begin=now_us();
        auto start = Clock::now();
        hpz::gpu::compress_async(in,shape,rel,archive.p,cap,results.p,st.s);
        check(cudaStreamSynchronize(st.s));
        auto mid = Clock::now();
        hpz::gpu::decompress_async(archive.p,cap,shape,out,results.p+1,st.s);
        check(cudaStreamSynchronize(st.s));
        auto end = Clock::now();
        if (i==repeats-1) finish=now_us();
        check(cudaMemcpy(stats,results.p,sizeof(stats),cudaMemcpyDeviceToHost));
        if (stats[0].status || stats[1].status || stats[0].bytes!=stats[1].bytes)
            throw std::runtime_error("GPU status encode="+std::to_string(stats[0].status)+
                                     " decode="+std::to_string(stats[1].status));
        if (i>=0) {
            enc.push_back(std::chrono::duration<double,std::milli>(mid-start).count());
            dec.push_back(std::chrono::duration<double,std::milli>(end-mid).count());
        }
    }
    if (const char *path = std::getenv("HPG_SAMPLE_LOG")) {
        std::ofstream f(path);
        f << begin << " " << finish << "\n" << std::setprecision(15);
        for (int i=0; i<repeats; ++i) f << enc[i] << " " << dec[i] << "\n";
        if (!f) throw std::runtime_error("failed to write sample log");
    }
    double c=median(enc), d=median(dec);
    std::printf("n=%llu fields=%d rel=%g bytes=%llu ratio=%.5f token_chunks=%u "
                "comp_ms=%.5f dec_ms=%.5f comp_GBs=%.5f dec_GBs=%.5f\n",
                (unsigned long long)n,fields,rel,(unsigned long long)stats[0].bytes,
                double(elements*4)/stats[0].bytes,stats[0].token_chunks,c,d,
                elements*4e-6/c,elements*4e-6/d);
    if (argc==7) {
        if (std::filesystem::exists(argv[6])) throw std::runtime_error("output file exists");
        std::ofstream file(argv[6],std::ios::binary);
        for (int j=0;j<fields;++j) {
            check(cudaMemcpy(column.data(),out[j],n*4,cudaMemcpyDeviceToHost));
            if (!file.write(reinterpret_cast<const char *>(column.data()),n*4))
                throw std::runtime_error("failed to write output");
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
