// Order-preserving velocity stream shared by both XYZ adapters. Each warp
// encodes 32 values of one axis as bit planes. One byte gives the plane
// count and selects direct or first-difference zigzag coding.
struct Steps {
    float value[3];
};

template<bool Pack>
__global__ void velocity_encode(const float *velocity, size_t n, const uint16_t *order,
                                Steps steps, uint8_t *codes, const uint32_t *offsets,
                                uint32_t *planes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = i % 32, axis = blockIdx.y;
    if (i - lane >= n) return;
    const unsigned group = axis * ((n + 31) / 32) + i / 32;
    const float value = i < n ? velocity[axis * n + (i & ~1023u) + order[i]] : 0;
    const int q = __float2int_rn(value / steps.value[axis]);
    const int prev = __shfl_up_sync(~0u, q, 1);
    const unsigned direct = hpz::detail::zigzag(q);
    const unsigned delta = hpz::detail::zigzag(lane ? q - prev : q);
    if constexpr (!Pack) {
        const int a = 32 - __clz(__reduce_or_sync(~0u, direct));
        const int b = 32 - __clz(__reduce_or_sync(~0u, delta));
        if (!lane) codes[group] = b < a ? b + 128 : a;
    } else {
        const unsigned code = codes[group], width = code & 127;
        const unsigned bits = code & 128 ? delta : direct;
        const unsigned start = offsets[group];
        for (unsigned j = 0; j < width; ++j) {
            const unsigned plane = __ballot_sync(~0u, (bits >> j) & 1);
            if (!lane) planes[start + j] = plane;
        }
    }
}

__global__ void velocity_decode(float *velocity, size_t n, Steps steps, const uint8_t *codes,
                                const uint32_t *offsets, const uint32_t *planes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = i % 32, axis = blockIdx.y;
    if (i - lane >= n) return;
    const unsigned group = axis * ((n + 31) / 32) + i / 32;
    const unsigned code = codes[group], width = code & 127;
    const unsigned start = offsets[group];
    unsigned bits = 0;
    for (unsigned j = 0; j < width; ++j)
        bits |= ((planes[start + j] >> lane) & 1) << j;
    int q = hpz::detail::unzigzag(bits);
    if (code & 128) {
        for (int d = 1; d < 32; d *= 2) {
            const int v = __shfl_up_sync(~0u, q, d);
            if (lane >= d) q += v;
        }
    }
    if (i < n) velocity[axis * n + i] = q * steps.value[axis];
}

__global__ void widths(const uint8_t *codes, uint32_t *out, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= groups) out[i] = i < groups ? codes[i] & 127 : 0;
}
