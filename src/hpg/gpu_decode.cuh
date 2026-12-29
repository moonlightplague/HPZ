#pragma once
#include "gpu_common.cuh"

namespace hpz::hpg_detail::resident {

// One prefix scan reconstructs all word offsets plus the particle and
// selector starts. Missing position blocks at the tail contribute zero.
struct Lengths {
    uint32_t particles, codes, words[6];
};

struct SumLengths {
    __host__ __device__ Lengths operator()(Lengths a, Lengths b) const {
        a.particles += b.particles;
        a.codes += b.codes;
        for (int k = 0; k < 6; ++k) a.words[k] += b.words[k];
        return a;
    }
};

struct Offsets {
    uint64_t *particles;
    uint32_t *codes;
    uint64_t *words[6];
};

__global__ void read_sizes(State *s, uint32_t fields, uint32_t slots, Lengths *sizes) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slots) return;
    Lengths row{};
    if (s->active) {
        const bool spatial = i < s->rec.position_blocks;
        if (spatial) {
            row.particles = s->view.particles[i];
            const unsigned runs = s->view.runs[i];
            if (!runs || runs > superblock || runs > row.particles || row.particles > tile)
                atomicExch(&s->error, 1u);
            row.codes = code_count(runs);
        }
        for (uint32_t j = spatial ? 0 : 2; j < stream_count(fields); ++j) {
            row.words[j] = s->view.streams[j].sizes[i];
            if (row.words[j] > superblock * 3) atomicExch(&s->error, 1u);
        }
    }
    sizes[i] = row;
}

__global__ void index_streams(State *s, uint32_t fields, uint32_t n, uint32_t slots,
                              const Lengths *sums, Offsets out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!s->active || i > slots) return;
    const auto t = sums[i];
    out.particles[i] = t.particles;
    out.codes[i] = t.codes;
    bool bad = i == slots && (t.particles != n || t.codes != s->rec.position_codes);
    for (int j = 0; j < stream_count(fields); ++j) {
        out.words[j][i] = t.words[j];
        bad |= i == slots && t.words[j] != s->rec.words[j];
    }
    if (bad) atomicExch(&s->error, 1u);
}

__device__ inline StreamView open_stream(const State &s, Offsets offsets, int j) {
    const auto &v = s.view.streams[j];
    return {v.codes, offsets.words[j], v.words};
}

__global__ void __launch_bounds__(position_decode_threads, 3)
read_positions(State *s, Offsets offsets, Axes<float> xyz, uint32_t *flags) {
    if (!s->active || blockIdx.x >= s->rec.position_blocks) return;
    if (__syncthreads_or(s->error != 0)) return;
    decode_positions_body(open_stream(*s,offsets,0), open_stream(*s,offsets,1),
                          offsets.particles, 0, s->view.runs, offsets.codes, s->position,
                          xyz, flags, &s->error, nullptr, nullptr);
}

__global__ void mark_lorenzo(const State *s, uint32_t *flags, uint32_t words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (s->active && s->velocity.shift && i < words) flags[i] = ~0u;
}

__global__ void check_slices(State *s, uint32_t slots, const SliceCounts *offsets) {
    if (!s->active) return;
    const SliceCounts total = offsets[slots];
    if (s->rec.first_codes != total.first_codes ||
        (!s->rec.token && s->rec.gap_codes != total.gap_codes))
        s->error = 1;
}

__global__ void rebuild_tables(State *s, uint16_t *lut) {
    if (!s->active || !s->rec.token) return;
    canonical(s->view.streams[5].codes + blockIdx.x * token_symbols,
              nullptr, lut + blockIdx.x * lut_entries, &s->error);
}

__global__ void read_tokens(State *s, const uint16_t *lut, const uint64_t *offsets,
                            uint32_t n, const uint16_t *sizes, const uint8_t *contexts, uint64_t *gaps) {
    if (!s->active || !s->rec.token) return;
    if (__syncthreads_or(s->error != 0)) return;
    decode_token_slices_body(lut, gap_token_contexts, false, offsets, s->view.streams[5].words,
                             n, sizes, contexts, gaps, &s->error);
}

__global__ void __launch_bounds__(slice_threads, 3)
read_motion(State *s, Offsets offsets, RunStarts starts, uint32_t n, const SliceCounts *slices,
            Axes<float> output, const uint64_t *gaps) {
    if (!s->active) return;
    if (__syncthreads_or(s->error != 0)) return;
    const VelocityStreamViews v{{open_stream(*s,offsets,2), open_stream(*s,offsets,3),
                                  open_stream(*s,offsets,4)}, open_stream(*s,offsets,5)};
    decode_velocity_slices_body(v, starts, n, full_velocity(s->velocity), slices, output,
                                &s->error, s->rec.token ? gaps : nullptr);
}

__global__ void restore_patches(State *s, uint32_t n, uint32_t fields, Channels<float> output) {
    if (!s->active) return;
    for (uint32_t i = blockIdx.x*blockDim.x+threadIdx.x; i < s->rec.patches; i += blockDim.x*gridDim.x) {
        const Patch p = s->view.patch[i];
        const uint32_t axis = p.key & 7, row = p.key >> 3;
        if (axis >= fields || row >= n || !isfinite(p.value)) atomicExch(&s->error, 1u);
        else output.data[axis][row] = p.value;
    }
}

inline void decode_one(State *s, const uint8_t *data, uint32_t n, uint32_t fields,
                       Channels<float> output, Result *out, cudaStream_t st) {
    const uint32_t slots = superblocks(n), stride = slots+1;
    Temp<Lengths> lengths(slots,st), sums(stride,st);
    Temp<uint64_t> starts(size_t(stream_count(fields)+1)*stride,st);
    Temp<uint32_t> codes(stride,st);
    Offsets offsets{starts.p, codes.p, {}};
    for (int j = 0; j < stream_count(fields); ++j) offsets.words[j] = starts.p + (j+1)*stride;
    open_chunk<<<1,1,0,st>>>(data, n, fields, s, out);
    read_sizes<<<grid_for(slots),block_size,0,st>>>(s, fields, slots, lengths.p);
    prefix(lengths.p, sums.p, slots, SumLengths{}, st);
    index_streams<<<grid_for(stride),block_size,0,st>>>(s, fields, n, slots, sums.p, offsets);
    const uint32_t words = (n+31)/32;
    Temp<uint32_t> flags(fields == 6 ? words : 0,st);
    if (flags.p) cuda_check(cudaMemsetAsync(flags.p,0,words*sizeof(uint32_t),st));
    read_positions<<<slots,position_decode_threads,0,st>>>(s, offsets, output.group(0), flags.p);
    if (fields == 6) {
        mark_lorenzo<<<grid_for(words),block_size,0,st>>>(s, flags.p, words);
        const RunStarts runs{flags.p};
        Temp<SliceCounts> counts(slots,st), slices(stride,st);
        constexpr int per_block = threads/warp_size;
        count_velocity_slices<<<(slots+per_block-1)/per_block,threads,0,st>>>(runs, n, counts.p);
        prefix(counts.p, slices.p, slots, AddSliceCounts{}, st);
        check_slices<<<1,1,0,st>>>(s, slots, slices.p);
        Temp<uint16_t> lut(gap_token_contexts*lut_entries,st), sizes(slots,st);
        Temp<uint64_t> gaps(n,st);
        Temp<uint8_t> contexts(n,st);
        cuda_check(cudaMemsetAsync(lut.p,0,gap_token_contexts*lut_entries*sizeof(uint16_t),st));
        rebuild_tables<<<gap_token_contexts,book_threads,0,st>>>(s, lut.p);
        prepare_gap_tokens<RunStarts,uint64_t,uint64_t><<<slots,slice_threads,0,st>>>(
            runs, nullptr, n, gaps.p, contexts.p, sizes.p);
        read_tokens<<<(slots+127)/128,128,0,st>>>(s, lut.p, offsets.words[5], n, sizes.p, contexts.p, gaps.p);
        read_motion<<<slots,slice_threads,0,st>>>(s, offsets, runs, n, slices.p, output.group(3), gaps.p);
    }
    restore_patches<<<grid_size(n),threads,0,st>>>(s,n,fields,output);
    cuda_check(cudaGetLastError());
}

} // namespace hpz::hpg_detail::resident
