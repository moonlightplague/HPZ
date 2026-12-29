#include "hpz/gpu.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using hpz::gpu::Shape;
using hpz::gpu::Result;
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class T>
struct Buffer {
    T *p{};
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n*sizeof(T))); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cudaFree(p); }
};
struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
};

Result get(Result *p, cudaStream_t stream) {
    Result r{};
    check(cudaMemcpyAsync(&r,p,sizeof(r),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    return r;
}

// Capture encode + decode together. Reject any hidden host task or data
// transfer inside the captured pipeline, then run it on a non-default stream.
template<class F>
void graph_roundtrip(cudaStream_t stream, F enqueue) {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    enqueue();
    check(cudaStreamEndCapture(stream, &graph));
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
    bool kernel = false;
    for (auto node : nodes) {
        cudaGraphNodeType type{};
        check(cudaGraphNodeGetType(node, &type));
        require(type != cudaGraphNodeTypeMemcpy && type != cudaGraphNodeTypeHost,
                "unexpected transfer or host node in GPU graph");
        kernel |= type == cudaGraphNodeTypeKernel;
    }
    require(kernel, "empty graph");
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    std::printf("CUDA graph: %zu nodes, no copies or host nodes\n", count);
}

enum class Pattern { ramp, constant, patches, token };

void test(Shape shape, double rel, hpz::Entropy entropy, Pattern pattern, bool errors=false) {
    const bool constant = pattern == Pattern::constant;
    const size_t n = shape.n, elements = n*shape.fields;
    const size_t capacity = hpz::gpu::capacity(shape);
    std::vector<float> input(elements), output(elements);
    // x increases in codec order; distinct bins or identical velocities for
    // each equal position keep this synthetic test independent of the sorter.
    for (size_t i = 0; i < n; ++i) {
        input[i] = constant ? 1.f : float(i % 4096);
        if (pattern == Pattern::patches) input[i] = 1e8f + float(i % 4096)*8.f;
        if (pattern == Pattern::token) input[i] = 0.f;
        input[n+i] = -17.f;
        input[2*n+i] = 0.f;
        if (shape.fields == 6) {
            input[3*n+i] = constant ? 0.f : float(int(i%4096)-int(std::min<size_t>(4096,n)/2));
            if (pattern == Pattern::token) input[3*n+i] = float(int(i%4096)/8 - 256);
            input[4*n+i] = -2.5f;
            input[5*n+i] = 0.f;
        }
    }
    Stream stream;
    auto st = stream.s;
    Buffer<float> src(elements), dst(elements);
    Buffer<uint8_t> archive(capacity);
    Buffer<Result> results(2);
    hpz::Fields fields{src.p,src.p+n,src.p+2*n,nullptr,nullptr,nullptr,n};
    if (shape.fields == 6) {
        fields.vx=src.p+3*n; fields.vy=src.p+4*n; fields.vz=src.p+5*n;
    }
    float *out[6]{};
    for (unsigned j=0;j<shape.fields;++j) out[j]=dst.p+j*n;
    check(cudaMemcpyAsync(src.p,input.data(),elements*4,cudaMemcpyHostToDevice,st));
    // Reuse nonzero storage to catch missing metadata writes.
    check(cudaMemsetAsync(archive.p,0xa5,capacity,st));
    // No synchronization or host length read between these calls.
    auto enqueue = [&] {
        hpz::gpu::compress_async(fields,shape,rel,archive.p,capacity,results.p,st,entropy);
        hpz::gpu::decompress_async(archive.p,capacity,shape,out,results.p+1,st);
    };
    if (pattern == Pattern::token) graph_roundtrip(st, enqueue);
    else enqueue();
    Result enc=get(results.p,st), dec=get(results.p+1,st);
    if (enc.status || dec.status) std::fprintf(stderr,"n=%zu enc=%u dec=%u\n", n, enc.status, dec.status);
    require(!enc.status && !dec.status && enc.bytes && enc.bytes==dec.bytes &&
            enc.token_chunks==dec.token_chunks,"GPU codec status or size mismatch");
    check(cudaMemcpy(output.data(),dst.p,elements*4,cudaMemcpyDeviceToHost));
    if (pattern == Pattern::token) {
        require(enc.token_chunks > 0, "Huffman stream not exercised");
        // Only VX varies. Restore order for this multiset comparison.
        std::sort(input.begin()+3*n,input.begin()+4*n);
        std::sort(output.begin()+3*n,output.begin()+4*n);
    }
    for (unsigned j=0;j<shape.fields;++j) {
        auto mm=std::minmax_element(input.begin()+j*n,input.begin()+(j+1)*n);
        const double bound=rel*(double(*mm.second)-*mm.first);
        for (size_t i=0;i<n;++i)
            require(std::abs(double(output[j*n+i])-input[j*n+i])<=bound,"pointwise bound");
    }
    if (errors) {
        Buffer<uint8_t> moved(enc.bytes);
        check(cudaMemcpyAsync(moved.p,archive.p,enc.bytes,cudaMemcpyDeviceToDevice,st));
        check(cudaMemsetAsync(archive.p,0,capacity,st));
        hpz::gpu::decompress_async(moved.p,enc.bytes,shape,out,results.p,st);
        require(!get(results.p,st).status,"relocated stream");
        hpz::gpu::decompress_async(moved.p,enc.bytes-1,shape,out,results.p,st);
        require(get(results.p,st).status==hpz::gpu::invalid_stream,"truncated stream");
        check(cudaMemsetAsync(moved.p,0,4*sizeof(uint64_t),st));
        hpz::gpu::decompress_async(moved.p,enc.bytes,shape,out,results.p,st);
        require(get(results.p,st).status==hpz::gpu::invalid_stream,"bad signature");
        hpz::gpu::compress_async(fields,shape,rel,archive.p,enc.bytes-1,results.p,st,entropy);
        require(get(results.p,st).status==hpz::gpu::insufficient_space,"small output");
        check(cudaMemsetAsync(src.p,255,4,st));
        hpz::gpu::compress_async(fields,shape,rel,archive.p,capacity,results.p,st,entropy);
        require(get(results.p,st).status==hpz::gpu::invalid_input,"nonfinite data");
    }
    std::printf("n=%zu fields=%u bytes=%llu OK\n",n,shape.fields,(unsigned long long)enc.bytes);
}
void host_staging_and_fallback() {
    constexpr Shape shape{131073, 6, 32768};
    constexpr double rel = 0.001;
    constexpr size_t budget = 18u << 20;
    std::vector<float> data(shape.n * shape.fields);
    hpz::Fields host{};
    const float **columns[] = {&host.x, &host.y, &host.z, &host.vx, &host.vy, &host.vz};
    host.n = shape.n;
    for (uint32_t axis = 0; axis < shape.fields; ++axis) {
        auto *column = data.data() + axis * shape.n;
        *columns[axis] = column;
        for (uint32_t i = 0; i < shape.n; ++i)
            column[i] = float(int((i * (axis + 3)) % 1999) - 999) * 0.015625f;
        column[shape.n - 1] = float(20 + axis);
    }
    const auto staged = hpz::gpu::compress_host(host, shape, rel);
    const auto streamed = hpz::gpu::compress_host(host, shape, rel, 0, hpz::Entropy::Token, budget);
    require(!staged.cpu_extrema && streamed.cpu_extrema, "Host range selection");
    require(streamed.shape.chunk == shape.chunk && staged.bytes == streamed.bytes,
            "GPU and CPU extrema must produce identical HPG1 archives");

    const auto reduced = hpz::gpu::compress_host(host, shape, rel, 0, hpz::Entropy::Token, 10u << 20);
    require(reduced.cpu_extrema && reduced.shape.chunk < shape.chunk, "Smaller input slot under pressure");
    Buffer<uint8_t> archive(reduced.bytes.size());
    Buffer<float> decoded(data.size());
    Buffer<Result> result(1);
    Stream stream;
    float *output[6]{};
    for (uint32_t axis = 0; axis < shape.fields; ++axis)
        output[axis] = decoded.p + axis * shape.n;
    check(cudaMemcpy(archive.p, reduced.bytes.data(), reduced.bytes.size(), cudaMemcpyHostToDevice));
    hpz::gpu::decompress_async(archive.p, reduced.bytes.size(), reduced.shape, output, result.p, stream.s);
    const auto status = get(result.p, stream.s);
    require(status.status == hpz::gpu::success && status.bytes == reduced.bytes.size(), "Decode reduced chunk archive");

    // Link and use the existing HPZ API alongside HPG1 in the same process.
    const auto classic = hpz::compress(host, {});
    require(hpz::inspect(classic.data(), classic.size()).particles == shape.n, "Classic API");
}

} // namespace

int main() try {
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    for (unsigned fields : {3u,6u}) {
        for (unsigned n : {1u,31u,1023u,1024u,1025u,4095u,4096u,4097u,12345u}) {
            test({n,fields,4096},1e-4,hpz::Entropy::Token,Pattern::ramp,n==12345);
        }
        test({8193,fields,8192},1e-3,hpz::Entropy::Golomb,Pattern::constant);
    }
    test({4097,3,4096},1e-4,hpz::Entropy::Token,Pattern::patches);
    test({262145,6,131072},1e-4,hpz::Entropy::Token,Pattern::token);
    host_staging_and_fallback();
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
