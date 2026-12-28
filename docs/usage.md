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

FAST is the default compression mode. The CLI also accepts `--fast` to select
it explicitly. The default tile size is 4096 particles. Use `--tile 1024`,
`--tile 2048`, or `--tile 4096` to adjust it. FAST decoding and `-v` verification
use the stored tile order.

For positions-only throughput, use `--pos-only --tile 1024` or set
`Options::positions_only = true` and `tile = 1024`.
This selects the specialized CUDA encoder. With host input, positions-only
FAST measures ranges on the CPU with up to 16 threads and uploads the
positions once. Device input keeps the range scan on the GPU.

Use `--high` or set `Options::mode = hpz::Mode::High` to sort each chunk as a
whole. This gives smaller files on [HACC XYZ](../benchmarks/hacc-xyz-comparison.md).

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

When compression needs global ranges, six-field and HIGH XYZ host inputs
that fit in half the currently free GPU memory are uploaded once and reused
across all chunks. The remaining memory is available for encoder workspace.
Larger inputs and FAST XYZ use a parallel CPU range scan and upload each
chunk once. A failed GPU allocation can cause a retry with this streaming
path. Pinned host arrays allow asynchronous transfers.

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
writes the decoded result to host arrays. Set `Options::streams` for compression
or pass the stream count to the decode overloads.
