# CLI and C++ API

## Input and output

A six-field input directory contains equally sized `xx.f32`, `yy.f32`, `zz.f32`,
`vx.f32`, `vy.f32`, and `vz.f32` files. A single input file contains interleaved
float32 particles in that field order. Positions-only input uses the three
position files or interleaved XYZ triples. The decoder writes a separate
float32 file per field.

Pass `-v ORIGINAL` during decompression to verify the decoded rows against the
source in codec order using the stored per-field bounds. See the
[quick start](../README.md#quick-start) for a six-field example.

## Positions only

Use `--pos-only` to compress only the position fields.

```sh
build/hpz -x -i path/to/hacc-positions -o positions.hpz --pos-only -m abs -e 0.25
build/hpz -d -i positions.hpz -o decoded-positions
```

## Compression modes

Compression defaults to FAST with Token entropy. Use `--fast` to select
FAST explicitly. The default tile size is 4096 particles, and `--tile 1024`,
`--tile 2048` and `--tile 4096` select supported sizes. FAST decoding and
`-v` verification use the stored tile order.

Use `--pos-only --tile 1024` or set `Options::positions_only = true` and
`Options::tile = 1024` to enable the specialized XYZ encoder on regular grids.

Use `--high` or `Options::mode = hpz::Mode::High` for chunk-wide sorting.
This gives smaller files on [HACC XYZ](../benchmarks/hacc-xyz-comparison.md).
Use `--entropy golomb` or `Options::entropy = hpz::Entropy::Golomb` to select
the Golomb-family coder.

```sh
build/hpz -x -i path/to/hacc-positions -o fast.hpz --pos-only --tile 1024 -m rel -e 1e-3
build/hpz -d -i fast.hpz -o decoded-fast -v path/to/hacc-positions
```

## Error bounds

`-m abs` applies the bound to each axis. `-m rel` scales it by each axis's
global range, and `-m rel-min` scales it by the smallest global range in each
group of three fields. `-e` sets the bound for both groups. Pass `-E` to set an
independent velocity bound.

Use `--domain loX,hiX,loY,hiY,loZ,hiZ` to supply the position box and skip
position range measurement in absolute mode.

## Chunking and GPU selection

The default chunk size is 33,554,432 particles. `--chunk` accepts 1,048,576 to
268,435,456. Chunks share a global quantization grid and run on up to three CUDA
streams by default. Set `--streams N` to change concurrency and `--device N` to
select the GPU. HPZ retries with one stream if a parallel CUDA allocation fails.

HPZ transfers fields directly between caller buffers and the GPU.
Pinned host arrays allow asynchronous transfers.

### CUDA memory pool reuse

For six-field FAST Token compression with 4096-particle tiles and one
effective worker, the CLI raises the CUDA memory pool release threshold
during compression and restores the previous value on exit from the call.
This applies with `--streams 1` and when the input fits in a single chunk.
For a nonempty input, let `n` be the lesser of the input and chunk particle
counts. The CLI targets the largest of 32 MiB, 16 bytes times `n`, and
32 bytes times `n` capped at 128 MiB. It rounds up to a multiple of 32 MiB
and preserves a higher threshold already set by CUDA or the caller.

The release threshold affects how much idle memory CUDA tries to retain
across synchronization points. Active allocations can exceed it. The
library C++ API uses the caller's pool configuration.

### Host input pipeline

When the input fields and encoder workspace fit in device memory, HPZ normally
uploads the fields once, computes global bounds on the GPU, and encodes from
those device buffers.
Device input uses its existing buffers directly. A fixed position domain
with an absolute error bound lets HPZ skip the position range scan.

FAST XYZ with multiple streams and more chunks than workers prefers to
stream the input even when the whole snapshot fits. If the active buffers
and workspace fit, HPZ reduces the first chunk on the GPU while the CPU
scans the remaining rows. Encoding reuses the first upload and overlaps
later uploads with encoding. Larger six-field inputs can use the same split
scan when all six ranges are needed and at least two full chunks are present.
HPZ merges the extrema before computing a single quantization grid for all chunks.

If the slots do not fit the estimate, or only some ranges are needed,
HPZ scans the required fields on the CPU before streaming the chunks.
Large host scans partition rows across up to 16 workers. GCC builds on x86-64
with glibc can select an AVX2 scan at runtime on supported processors.

With `--fast --entropy token -m rel --tile 4096 --streams 1`
and a split range scan, HPZ prefetches the next chunk
during encoding. CUDA events order upload completion and input slot reuse
across streams. Each encoded chunk is downloaded in a single batch. The
prefetch buffer needs up to 24 bytes per configured chunk particle.

HPZ checks available device memory before staging the full input. If a CUDA
allocation still fails, it releases the staged buffer before retrying via
the host scan and chunk uploads. An allocation retry can cause additional
transfers. The C++ API uses the same policy.

For input already on the selected GPU, set `Fields::on_device = true` to
reuse the caller's arrays for both passes. The original `hpz::compress`
function returns the compressed file in host memory.

## Token entropy coding and verification statistics

Use `--entropy token` to enable [optional token coding](method.md#entropy-coding)
and `--stats FILE` with `-v` to write verification statistics as JSON.

```sh
build/hpz -x -i path/to/hacc-snapshot -o particles.hpz -m rel -e 0.001 --entropy token
build/hpz -d -i particles.hpz -o decoded -v path/to/hacc-snapshot --stats verification.json
```

## C++ API

The C++ API is in [hpz.hpp](../include/hpz/hpz.hpp). Set
`Options::positions_only = true` to encode positions alone. The API accepts
host or device input and can decode into host or device arrays. Call `inspect`
for the file's row and chunk counts, or `decompress_chunk` to read one chunk into
host arrays. Allocate up to the compression chunk size per field for a single
chunk output. `decompress_verified` verifies against the original fields and
writes the decoded result to host arrays. Set `Options::streams` for compression
or pass the stream count to the decode overloads.

Unverified six-field host decoding with one worker overlaps the position-field
download with velocity reconstruction after the position checks pass. Device
outputs and verified decoding retain their existing order so validation finishes
before returning data. The overlap reuses the existing output allocation and
adds one CUDA stream for the call.

### Device input and device archive

Use `hpz::DeviceCompressor` to keep the input and the final HPZ v2
archive on the selected GPU. Synchronize any producer streams before calling
the compressor. The call returns when all output bytes are ready for download.

```cpp
hpz::Fields fields{dx, dy, dz, nullptr, nullptr, nullptr, n, true};
hpz::Options options;
options.positions_only = true;
options.mode = hpz::Mode::Fast;
options.tile = 1024;
options.eps_pos = 1e-3;
options.entropy = hpz::Entropy::Golomb;

hpz::DeviceCompressor compressor;
hpz::DeviceArchive archive = compressor.compress(fields, options);
// archive.data points to archive.size bytes of GPU memory.
```

Reuse the compressor to amortize allocations. The compressor owns the
returned memory. Finish reading it before the next call or destruction.
Use one instance per concurrent caller. Neither writer computes checksums.
See the [v2 directory layout](method.md#hpz-v2-record-layouts).

FAST XYZ with up to 2,147,483,647 points, tile-aligned chunk sizes and no
explicit domain scans the input, encodes all tiles together and packs the
streams on the GPU. Allow memory for the input, full-snapshot tile slots,
scan scratch and the complete archive.

For FAST six-field multiset encoding without an explicit domain, the writer
uses one encoding stream and copies each packed chunk directly into device
output. The output can grow if later chunks are larger than expected.
Range summaries, layout sizes, Token histograms and codebooks, headers
and directory entries still cross the host boundary. Encoded payloads and
tile tables stay on the GPU. HIGH, explicit domains, Lorenzo velocities,
exception retries and unsupported configurations can use host assembly
and upload. A device allocation failure during six-field packing can
also trigger a retry through the host writer.
