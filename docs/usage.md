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

Compression defaults to FAST. With `Options::entropy = hpz::Entropy::Auto`
or no CLI entropy flag, HPZ selects Golomb for six-field FAST at tile
size 4096. HIGH, positions-only and other tile sizes retain Token.
Set `--entropy token` to reproduce the previous six-field encoder.
The default tile size is 4096 particles, and `--tile 1024`,
`--tile 2048` and `--tile 4096` select supported sizes. FAST decoding and
`-v` verification use the stored tile order.

Use `--pos-only --tile 1024` or set `Options::positions_only = true` and
`Options::tile = 1024` to enable the specialized XYZ encoder on regular grids.

Use `--high` or `Options::mode = hpz::Mode::High` for chunk-wide sorting.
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

### Reusing host output memory

Call `hpz::compress_into(fields, options, dst, capacity)` with a non-null,
non-overlapping host buffer. It returns the number of archive bytes written.
A short buffer raises `std::length_error` without writing any bytes. When
the output size is unknown, `hpz::compress` still returns an owning vector.

For resident six-field FAST inputs eligible for joint device packing, HPZ
downloads the archive straight into the supplied buffer. Reuse a pinned
buffer across calls to avoid allocating and initializing a new host vector.
Other paths build the usual archive and copy it into the supplied buffer.
The caller owns the buffer and can reuse it after the synchronous call.

### CUDA memory pool reuse

For six-field FAST compression with Auto or Token, 4096-particle tiles and one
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

With `--fast -m rel --tile 4096 --streams 1`, Auto or Token entropy
and a split range scan, HPZ prefetches the next chunk
during encoding and overlaps CRC32 with the next chunk's encoding. The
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

### Device input and device archive

Use `hpz::DeviceCompressor` to keep the full XYZ or six-field input and the final HPZ v1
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
Use one instance per concurrent caller. The device path scans the original
coordinates each time, encodes all tiles together, packs the streams and
computes CRC32 on the GPU. Only range, layout and header metadata cross
the host boundary. Allow memory for the input, full-snapshot tile slots,
scan scratch and the complete archive. The device path uses the default
stream and preserves the configured chunk boundaries in the file.

For six fields, provide all six device pointers and use the default FAST
configuration. Each axis has its own range. Set both relative bounds.

```cpp
hpz::Fields fields{dx, dy, dz, dvx, dvy, dvz, n, true};
hpz::Options options;
options.eps_pos = options.eps_vel = 1e-3;
hpz::DeviceCompressor compressor;
auto archive = compressor.compress(fields, options);
```

Device packing requires FAST, at most 2,147,483,647 particles, tile-aligned
chunk sizes and no explicit domain. XYZ supports all three tile sizes.
Six-field Golomb supports the following [grids](method.md#sorting-and-coding)
with finite float32 spans and reciprocal steps.

| Scheme | Tile size | Key widths |
| --- | --- | --- |
| K | 4096 | Up to 32 position bits and 30 velocity bits (three equal-width axes) |
| L | 1024 or 4096 | Up to 51 significant position bits |

Empty inputs, unsupported settings and retries for out-of-bound first
quantization candidates use the host archive writer followed by a device
upload. The six-field writer can also retry with chunk buffers when
full-snapshot scratch allocation fails. The returned archive has the
same lifetime and format in each case.

With host input, `hpz::compress` also uses the joint GPU writer when the
snapshot can be staged in full and satisfies these requirements. It
downloads the completed archive into the returned vector.
