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
268,435,456. Chunks share a global quantization grid. One host thread
processes chunks in file order on one CUDA stream. The CLI accepts positive
`--streams N` values for compatibility. Select the GPU with `--device N`.

HPZ transfers fields directly between caller buffers and the GPU.
Pinned host arrays allow asynchronous transfers.

### CUDA memory pool reuse

For six-field FAST Token compression with 4096-particle tiles, the CLI raises the CUDA memory pool release threshold
during compression and restores the previous value on exit from the call.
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

If the estimated workspace and inputs exceed available device memory, the
calling thread scans the required fields for extrema and uploads each chunk
once. A device allocation failure during staging or encoding releases the
staged input and retries with the same fallback, which can repeat transfers.
Both paths compute error bounds, steps, offsets and bit widths on the GPU.
Packing needs device space for one compressed chunk in addition to the encoded
streams. Allocation failures in the fallback propagate to the caller.

For input already on the selected GPU, set `Fields::on_device = true` to
reuse the caller's arrays for both passes. The compressed file is returned
in host memory in all cases.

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
writes the decoded result to host arrays. The stream-count arguments remain for compatibility.

## HPG1 asynchronous API

Include [hpz/gpu.hpp](../include/hpz/gpu.hpp) and link the same HPZ library.
For FAST with 4096-particle tiles and a shared relative error tolerance, call
`hpz::gpu::compress_async` and `hpz::gpu::decompress_async` with device buffers
and a CUDA stream. Pass separate device result buffers and check status after
completion. The HPG1 core, archive, and effective byte count stay on the device.
The caller supplies the device output capacity and uses the same shape for
decoding. HPG1 accepts trusted archives and has its own format.

Use `hpz::gpu::compress_host` with host fields and the selected device if the
application needs a host HPG1 archive. It stages the snapshot and scans extrema
on the GPU when estimated memory fits. On a low budget or allocation failure,
the calling thread scans the global extrema once. The GPU computes the
quantization parameters from those extrema and encodes each chunk into a reused
output buffer. The returned shape contains the actual chunk size for decoding.
Legacy HPZ callers keep their existing API and archive compatibility.

Build the HPG1 benchmarks with `-DHPZ_BUILD_BENCHMARKS=ON`. `hpz_hpg_bench`
measures the device API on resident inputs and outputs. `hpz_hpg_host_bench`
measures the host wrapper including upload and archive download; compile the
same source without `HPZ_USE_HOST_API` against the device-only library to
compare explicit host transfers.
