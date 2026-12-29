#pragma once
#include "gpu_common.cuh"

namespace hpz::hpg_detail::resident {

using Gap = uint64_t;
using Tokens = TokenInput<GapValues<Gap>>;
template<bool Six>
using Sort = TileSort<uint64_t, tile, true, Six>;

template<bool Six>
__global__ void __launch_bounds__(Sort<Six>::threads, 2)
encode_spatial(State *s, Channels<const float> input, uint32_t n, TileSlots slots,
               uint64_t *keys, uint32_t *rows, uint8_t *masks) {
    encode_tiles_body<uint64_t, tile, true, Six>(input, n, s->grid, s->position, s->velocity,
                                               slots, keys, rows, masks, &s->flags, {});
}

// For wide joint keys, the original HPZ switches to per-axis Lorenzo
// residuals. Mark every item as a new segment in the existing sliced encoder.
// Only the low 3*bits are decoded as the full Hilbert velocity key.
__global__ void prepare_wide_keys(const State *s, Axes<const float> input, uint32_t n,
                                  const uint32_t *rows, uint64_t *keys) {
    const VelocityParams v = s->velocity;
    if (!v.shift) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        QuantizedVelocity q{};
        for (int j = 0; j < 3; ++j) {
            bool valid = true;
            q.axes[j] = quantize_velocity(input.data[j][rows[i]], v, j, valid);
        }
        keys[i] = velocity_key(q, v) | (uint64_t(i & 1) << (3 * v.bits));
    }
}

__global__ void plan_motion(const State *s, const uint64_t *keys, uint32_t n, VelocityPlans plan) {
    __shared__ VelocityPlanScratch<Gap> scratch;
    const uint32_t start = blockIdx.x * superblock;
    const uint32_t valid = min(uint32_t(superblock), n - start);
    plan_velocity_slice(keys + start, valid, full_velocity(s->velocity),
                        plan.codes + blockIdx.x * velocity_plan_codes, plan.layouts[blockIdx.x], scratch);
}

struct DeviceStarts {
    const uint64_t *keys;
    const State *state;
    __device__ bool operator()(uint32_t i) const {
        return KeyStarts<uint64_t>{keys, 3 * state->velocity.bits}(i);
    }
};

__global__ void allocate_record(State *s, uint8_t *data, size_t capacity, uint32_t fields,
                                uint32_t slots, const TileLayout *position, const SliceLayout *motion,
                                const uint64_t *token, const uint32_t *patches, uint32_t n, Result *r) {
    s->active = false;
    if (r->status) return;
    if ((s->flags & invalid_input) || s->error) {
        r->status = gpu::invalid_input;
        return;
    }
    const auto p = position[slots];
    Record a{};
    a.position_blocks = p.blocks;
    a.position_codes = p.codes;
    a.words[0] = p.cell_words;
    a.words[1] = p.count_words;
    a.patches = patches[n];
    if (fields == 6) {
        const auto m = motion[slots];
        a.first_codes = m.counts.first_codes;
        a.gap_codes = m.counts.gap_codes;
        for (int k = 0; k < 4; ++k) a.words[2+k] = m.words[k];
        // Both branches have a size table. Compare actual word-padded sizes.
        if (token && 4*token[slots]+bins < 4ull*m.words[3]+a.gap_codes) {
            a.token = 1;
            a.gap_codes = bins;
            a.words[5] = token[slots];
        }
    }
    const size_t bytes = record_bytes(a, fields, slots);
    if (bytes > capacity - r->bytes) {
        r->status = gpu::insufficient_space;
        return;
    }
    uint8_t *base = data + r->bytes;
    *reinterpret_cast<Record *>(base) = a;
    s->rec = a;
    s->view = bind(base, a, fields, slots);
    // Zero only alignment bytes so the archive has no uninitialized padding.
    const int final_stream = stream_count(fields)-1;
    const auto &last = s->view.streams[final_stream];
    for (auto *p = last.codes + selectors(a, final_stream);
         p < reinterpret_cast<uint8_t *>(s->view.patch); ++p) *p = 0;
    s->active = true;
    r->bytes += bytes;
    r->token_chunks += a.token;
}

__global__ void store_positions(const State *s, TileSlots input, const TileLayout *offsets) {
    if (!s->active) return;
    const uint32_t slot = blockIdx.x;
    const auto a = offsets[slot], b = offsets[slot+1];
    if (a.blocks == b.blocks) return;
    const auto &v = s->view;
    if (!threadIdx.x) {
        v.particles[a.blocks] = b.particles - a.particles;
        v.runs[a.blocks] = b.runs - a.runs;
        v.streams[0].sizes[a.blocks] = b.cell_words - a.cell_words;
        v.streams[1].sizes[a.blocks] = b.count_words - a.count_words;
    }
    for (uint32_t i = threadIdx.x; i < b.codes - a.codes; i += blockDim.x) {
        v.streams[0].codes[a.codes+i] = input.cell_codes[slot*codes_per_superblock+i];
        v.streams[1].codes[a.codes+i] = input.count_codes[slot*codes_per_superblock+i];
    }
    for (uint32_t i = threadIdx.x; i < b.cell_words - a.cell_words; i += blockDim.x)
        v.streams[0].words[a.cell_words+i] = input.cells[size_t(slot)*input.cell_stride+i];
    for (uint32_t i = threadIdx.x; i < b.count_words - a.count_words; i += blockDim.x)
        v.streams[1].words[a.count_words+i] = input.counts[size_t(slot)*input.count_stride+i];
}

__global__ void store_motion(const State *s, const uint64_t *keys, uint32_t n, const uint8_t *codes,
                             const SliceLayout *offsets) {
    if (!s->active) return;
    SlicedStreams output{};
    for (int k = 0; k < 4; ++k) output.data[k] = s->view.streams[2+k];
    write_velocity_slices_body<uint64_t, Gap>(keys, n, full_velocity(s->velocity), codes, offsets,
                                              output, s->rec.token);
}

__global__ void store_tokens(const State *s, Tokens input, const TokenCode *book,
                             const uint64_t *offsets, const uint8_t *lengths) {
    if (!s->active || !s->rec.token) return;
    const PackedStream out = s->view.streams[5];
    const unsigned i = blockIdx.x;
    if (!threadIdx.x) out.sizes[i] = offsets[i+1] - offsets[i];
    for (unsigned j = i*blockDim.x+threadIdx.x; j < bins; j += gridDim.x*blockDim.x)
        out.codes[j] = lengths[j];
    write_token_slices_body(input, book, offsets, out.words);
}

__global__ void store_patches(const State *s, Channels<const float> input, uint32_t n,
                              const uint8_t *masks, const uint32_t *rows, const uint32_t *offsets) {
    if (!s->active || !s->rec.patches) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t row = rows[i];
    uint32_t j = offsets[i];
    for (unsigned mask = masks[row]; mask; mask &= mask-1) {
        const unsigned axis = __ffs(mask) - 1;
        s->view.patch[j++] = {(i << 3) | axis, input.data[axis][row]};
    }
}

struct PatchCount {
    const uint8_t *masks;
    const uint32_t *rows;
    __device__ uint32_t operator()(uint32_t i) const { return __popc(masks[rows[i]]); }
};

template<bool Six>
void encode_one(State *s, Channels<const float> input, uint32_t n, uint8_t *data, size_t capacity,
                bool token, Result *out, cudaStream_t st) {
    const uint32_t blocks = superblocks(n);
    const uint32_t mv = Six ? blocks : 0;
    const uint32_t tk = Six && token ? blocks : 0;
    constexpr uint32_t cell_stride = 64 * codes_per_superblock;
    constexpr uint32_t count_stride = 12 * codes_per_superblock;
    Temp<uint32_t> rows(n,st), patch_offsets(n+1,st);
    Temp<uint8_t> masks(n,st), pcodes(2*blocks*codes_per_superblock,st);
    Temp<uint64_t> keys(Six ? n : 0,st);
    Temp<uint32_t> cells(size_t(blocks)*cell_stride,st), counts(size_t(blocks)*count_stride,st);
    Temp<TileLayout> layouts(blocks,st), positions(blocks+1,st);
    TileSlots slots{pcodes.p, pcodes.p+blocks*codes_per_superblock, cells.p, counts.p,
                    cell_stride, count_stride, layouts.p};
    constexpr int shared = sizeof(typename Sort<Six>::Scratch);
    encode_spatial<Six><<<(n+tile-1)/tile, Sort<Six>::threads, shared, st>>>(
        s, input, n, slots, keys.p, rows.p, masks.p);
    cuda_check(cudaGetLastError());
    prefix(layouts.p, positions.p, blocks, AddTileLayout{}, st);
    auto sizes = thrust::make_transform_iterator(thrust::counting_iterator<uint32_t>(0),
                                                PatchCount{masks.p, rows.p});
    prefix(sizes, patch_offsets.p, n, Add<uint32_t>{}, st);

    Temp<SliceLayout> slices(mv,st), offsets(mv+1,st);
    Temp<uint8_t> codes(mv*velocity_plan_codes,st);
    Temp<Gap> gaps(tk ? n : 0,st);
    Temp<uint8_t> contexts(tk ? n : 0,st), lengths(tk ? bins : 0,st);
    Temp<uint16_t> gap_counts(tk,st), words(tk,st);
    Temp<uint32_t> histogram(tk ? bins : 0,st);
    Temp<TokenCode> book(tk ? bins : 0,st);
    Temp<uint64_t> token_offsets(tk ? tk+1 : 0,st);
    Tokens tokens{{gaps.p}, n, gap_counts.p, contexts.p};
    if constexpr (Six) {
        prepare_wide_keys<<<grid_for(n), block_size, 0, st>>>(s, input.group(3), n, rows.p, keys.p);
        plan_motion<<<blocks, slice_threads, 0, st>>>(s, keys.p, n, {codes.p, slices.p});
        prefix(slices.p, offsets.p, blocks, AddSliceLayout{}, st);
        if (token) {
            cuda_check(cudaMemsetAsync(histogram.p, 0, bins*sizeof(uint32_t), st));
            prepare_gap_tokens<DeviceStarts, uint64_t, Gap, true><<<blocks, slice_threads, 0, st>>>(
                {keys.p, s}, keys.p, n, gaps.p, contexts.p, gap_counts.p, histogram.p);
            build_books<<<gap_token_contexts, book_threads, 0, st>>>(histogram.p, lengths.p, book.p, &s->error);
            plan_token_slices<<<blocks, token_threads, 0, st>>>(tokens, book.p, words.p);
            auto w = thrust::make_transform_iterator(words.p, WordCount{});
            prefix(w, token_offsets.p, blocks, Add<uint64_t>{}, st);
        }
    }
    allocate_record<<<1,1,0,st>>>(s, data, capacity, Six ? 6 : 3, blocks, positions.p, offsets.p,
                                  token_offsets.p, patch_offsets.p, n, out);
    store_positions<<<blocks, 128, 0, st>>>(s, slots, positions.p);
    if constexpr (Six) {
        store_motion<<<blocks, slice_threads, 0, st>>>(s, keys.p, n, codes.p, offsets.p);
        if (token) store_tokens<<<blocks,token_threads,0,st>>>(s,tokens,book.p,token_offsets.p,lengths.p);
    }
    store_patches<<<grid_for(n),block_size,0,st>>>(s,input,n,masks.p,rows.p,patch_offsets.p);
    cuda_check(cudaGetLastError());
}
} // namespace hpz::hpg_detail::resident
