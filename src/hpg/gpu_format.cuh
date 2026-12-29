#pragma once
#include "hpz/gpu.hpp"
#include "../morton.cuh"

namespace hpz::hpg_detail::resident {

using gpu::Result;
using gpu::Shape;
constexpr uint32_t signature = 0x31475048; // HPG1 on little-endian CUDA devices
constexpr uint32_t bins = token_symbols * gap_token_contexts;
constexpr uint32_t tile = 4096;

struct Header {
    uint64_t n, bytes;
    uint32_t magic, fields, chunk, reserved;
    PositionParams position;
    VelocityParams velocity;
};

struct Record {
    uint32_t position_blocks, position_codes, first_codes, gap_codes;
    uint32_t words[6];  // cells, counts, first X/Y/Z, gaps
    uint32_t token, patches;
};

// A patch saves one original float and its (row, field) in codec order.
struct Patch { uint32_t key; float value; };
static_assert(sizeof(Header) == 152 && sizeof(Record) == 48 && sizeof(Patch) == 8);

__host__ __device__ inline size_t align8(size_t n) { return (n + 7) & ~size_t(7); }

// Internal pointers never enter the archive. Rebuild them from the same layout
// for both directions. All array starts are naturally aligned.
struct View {
    uint16_t *particles, *runs;
    PackedStream streams[6];
    Patch *patch;
};

struct State {
    Extent grid;
    PositionParams position;
    VelocityParams velocity;
    uint32_t range[12];
    uint32_t flags, error;
    bool active;
    Record rec;
    View view;
};

__device__ inline size_t selectors(const Record &r, int j) {
    return j < 2 ? r.position_codes : j == 5 ? r.gap_codes : r.first_codes;
}

// XYZ has two encoded streams (Morton deltas and run lengths).
// Six fields add three velocity residual streams and one gap stream.
__host__ __device__ inline int stream_count(int fields) { return fields == 3 ? 2 : 6; }

__device__ inline size_t record_bytes(const Record &r, int fields, uint32_t slices) {
    size_t size = sizeof(Record) + size_t(4) * r.position_blocks;
    for (int j = 0; j < stream_count(fields); ++j) {
        const size_t blocks = j < 2 ? r.position_blocks : slices;
        size += size_t(4) * r.words[j] + 2 * blocks + selectors(r, j);
    }
    return align8(size) + size_t(r.patches) * sizeof(Patch);
}

__device__ inline View bind(uint8_t *base, const Record &r, int fields, uint32_t slices) {
    View v{};
    auto *w = reinterpret_cast<uint32_t *>(base + sizeof(Record));
    for (int j = 0; j < stream_count(fields); ++j) {
        v.streams[j].words = w;
        w += r.words[j];
    }
    v.particles = reinterpret_cast<uint16_t *>(w);
    v.runs = v.particles + r.position_blocks;
    auto *sz = v.runs + r.position_blocks;
    for (int j = 0; j < stream_count(fields); ++j) {
        v.streams[j].sizes = sz;
        sz += j < 2 ? r.position_blocks : slices;
    }
    auto *codes = reinterpret_cast<uint8_t *>(sz);
    for (int j = 0; j < stream_count(fields); ++j) {
        v.streams[j].codes = codes;
        codes += selectors(r, j);
    }
    v.patch = reinterpret_cast<Patch *>(base + align8(codes - base));
    return v;
}

// Range reduction leaves complemented minima and ordered maxima on device.
// Compute the same per-field steps, safety margin, and Morton/Hilbert widths
// as the original FAST path. Fail before quantizing an unsupported range.
__device__ inline float from_ordered(uint32_t bits) {
    return __uint_as_float(bits & 0x80000000u ? bits & 0x7fffffffu : ~bits);
}

__device__ inline bool parameters(State &s, int fields, double rel) {
    PositionParams p{};
    VelocityParams v{};
    for (int j = 0; j < fields; ++j) {
        const float lo = from_ordered(~s.range[2*j]), hi = from_ordered(s.range[2*j+1]);
        if (!isfinite(lo) || !isfinite(hi) || lo > hi) {
            s.flags |= invalid_input;
            return false;
        }
        s.grid.lo[j] = lo;
        s.grid.hi[j] = hi;
        const double span = double(hi) - lo;
        const double bound = span * rel;
        if (!isfinite(bound)) return false;
        const float limit = __double2float_rd(fmin(bound, double(FLT_MAX)));
        const double mag = fmax(fabs(double(lo)), fabs(double(hi)));
        const double ulp = ldexp(1.0, ilogb(fmax(mag, 1e-30)) - 23);
        const double margin = bound == 0 ? 1.0 : fmax(0x1p-16, 2 * ulp / bound);
        float step = margin >= 1.0 ? 0.f :
            float(fmin(2.0 * bound * (1.0 - margin), double(FLT_MAX)));
        if (j < 3) {
            p.lo[j] = lo;
            p.bound[j] = limit;
            if (step == 0 || !isfinite(__fmaf_rn(.5f,step,lo))) continue;
            const double last = floor(span / step) + 1;
            if (last >= cell_limit) return false;
            p.step[j] = step;
            p.inv[j] = float(1.0 / step);
            p.cmax[j] = uint32_t(last);
        } else {
            const int a = j - 3;
            v.bound[a] = limit;
            if (lo == hi && (step == 0 || fabs(double(lo)/step) >= INT16_MAX - 1)) step = fabsf(lo);
            if (step == 0) continue;
            const double l = floorf(lo/step) - 1.0, h = ceilf(hi/step) + 1.0;
            if (l < INT16_MIN || h > INT16_MAX) return false;
            v.step[a] = step;
            v.inv[a] = float(1.0 / step);
            v.offset[a] = -int(l);
            v.bits = max(int(v.bits), bit_length(uint32_t(h-l)));
        }
    }
    p.bits = bit_length(::hpz::detail::morton(p.cmax[0], p.cmax[1], p.cmax[2]) | 1ull);
    if (fields == 6) {
        v.bits = max(1, int(v.bits));
        v.key_bits = min(3 * v.bits, 64 - p.bits);
        v.shift = 3 * v.bits - v.key_bits;
    }
    s.position = p;
    s.velocity = v;
    return true;
}

__global__ void start_encode(State *s, Header *h, Shape shape, double rel, Result *r) {
    if (!parameters(*s, shape.fields, rel)) {
        r->status = (s->flags & invalid_input) ? gpu::invalid_input : gpu::unsupported_grid;
        // Later kernels can still be enqueued without a host decision.
        s->grid = {};
        s->position = {};
        s->position.bits = 1;
        s->velocity = {};
        if (shape.fields == 6) {
            s->velocity.bits = 1;
            s->velocity.key_bits = 3;
        }
        return;
    }
    h->n = shape.n;
    h->chunk = shape.chunk;
    h->fields = shape.fields;
    h->position = s->position;
    h->velocity = s->velocity;
    r->bytes = sizeof(Header);
}

__global__ void commit(Header *h, const State *s, Result *r) {
    if (s->error && !r->status) r->status = gpu::invalid_input;
    if (r->status) {
        r->bytes = 0;
        return;
    }
    h->bytes = r->bytes;
    h->magic = signature;
}

__global__ void open_file(const Header *h, size_t capacity, Shape shape, State *s, Result *r) {
    const auto &v = h->velocity;
    const auto &p = h->position;
    if (h->magic != signature || h->n != shape.n || h->chunk != shape.chunk ||
        h->fields != shape.fields || h->bytes < sizeof(Header) || h->bytes > capacity ||
        p.bits < 1 || p.bits > 63 || (shape.fields == 6 &&
        (v.bits < 1 || v.bits > 16 || v.key_bits != min(3*v.bits, 64-p.bits) ||
         v.key_bits + v.shift != 3*v.bits))) {
        r->status = gpu::invalid_stream;
        return;
    }
    s->position = p;
    s->velocity = v;
    r->bytes = sizeof(Header);
}

__global__ void open_chunk(const uint8_t *data, uint32_t n, uint32_t fields, State *s, Result *r) {
    s->active = false;
    if (r->status) return;
    const size_t avail = reinterpret_cast<const Header *>(data)->bytes - r->bytes;
    const uint32_t slots = (n + superblock - 1) / superblock;
    if (avail < sizeof(Record)) {
        r->status = gpu::invalid_stream;
        return;
    }
    const auto *base = data + r->bytes;
    const Record a = *reinterpret_cast<const Record *>(base);
    const size_t size = record_bytes(a, fields, slots);
    if (!a.position_blocks || a.position_blocks > slots || a.position_codes > slots*32 ||
        (fields == 3 && (a.first_codes || a.gap_codes || a.words[2] || a.words[3] || a.words[4] || a.words[5])) ||
        a.first_codes > slots*32 || a.patches > fields*n || a.token > 1 ||
        (a.token ? (fields != 6 || a.gap_codes != bins) : a.gap_codes > slots*32) ||
        size > avail) {
        r->status = gpu::invalid_stream;
        return;
    }
    s->rec = a;
    s->view = bind(const_cast<uint8_t *>(base), a, fields, slots);
    s->active = true;
    r->bytes += size;
    r->token_chunks += a.token;
}

__global__ void finish_decode(const Header *h, const State *s, Result *r) {
    if (s->error || r->status || r->bytes != h->bytes) {
        r->status = gpu::invalid_stream;
        r->bytes = 0;
    }
}
} // namespace hpz::hpg_detail::resident
