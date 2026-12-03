# HPZ

HPZ is a GPU error-bounded compressor for HACC particle snapshots. HIGH mode
compresses all six fields `x y z vx vy vz` or positions alone. Each chunk uses
one global sort and emits rows in codec order.

## Build

Use Linux, a CUDA-capable NVIDIA GPU, CUDA 12.8 or newer, a C++17 compiler,
CMake 3.24 or newer, and zlib. The build below targets the RTX 5090 and uses the
same CUDA 12.8 and bundled CUB 2.7 combination as the research prototype. Set
`CMAKE_CUDA_ARCHITECTURES` for your GPU.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
ctest --test-dir build --output-on-failure
```

## Compress, decompress, and verify

```sh
build/hpz -x -i path/to/hacc-snapshot -o particles.hpz -m rel -e 0.001
build/hpz -d -i particles.hpz -o decoded-particles -v path/to/hacc-snapshot
```

A six-field input directory contains equally sized `xx.f32`, `yy.f32`, `zz.f32`,
`vx.f32`, `vy.f32`, and `vz.f32` files. A single input file contains interleaved
float32 particles in that field order. The decoder writes a separate float32
file per field. Pass `-v ORIGINAL` to verify decompressed rows against the source
in codec order using the stored per-field bounds.

For positions alone, pass `--pos-only`. A positions-only interleaved input
contains XYZ triples.

```sh
build/hpz -x -i path/to/hacc-positions -o positions.hpz --pos-only -m abs -e 0.25
build/hpz -d -i positions.hpz -o decoded-positions
```

`-m abs` applies the bound to each axis. `-m rel` scales it by each axis's
global range, and `-m rel-min` scales it by the smallest global range in each
group of three fields. `-e` sets the bound for both groups. Pass `-E` to set an
independent velocity bound.

Use `--domain loX,hiX,loY,hiY,loZ,hiZ` to supply the position box and skip
position range measurement in absolute mode. HPZ accepts finite fields and
checks every value against its reconstructed value. Finite values that miss the
bound are stored as lossless exceptions. The position grid supports up to 21
bits per axis, and velocity coordinates use signed 16-bit integers.

The default chunk size is 33,554,432 particles. `--chunk` accepts 1,048,576 to
268,435,456. Chunks are processed serially with a shared grid. Set
`--device N` to select the CUDA device. Velocities use Hilbert-key multisets
when the composite key fits in 64 bits, with Lorenzo residuals for wider keys.

The C++ API is in [hpz.hpp](include/hpz/hpz.hpp). Set
`Options::positions_only = true` to encode positions alone. The API accepts
host or device input and can decode into host or device arrays. Call `inspect`
for the file's row and chunk counts, or `decompress_chunk` to read one chunk into
host arrays. Allocate up to the compression chunk size per field for a single
chunk output. `decompress_verified` verifies against the original fields and
writes the decoded result to host arrays.

## HACC regression checks

Run the following against the SDRBench HACC medium snapshot to check the v1
chunk hashes and the reference prototype's stream hashes for the first 1 million
and 4 million particles.

```sh
python3 tests/hacc_golden.py build/hpz path/to/EXASKY-HACC-data-medium-size --six-fields
```

The full 280,953,867-particle snapshot passed strict, order-aware verification
for all six fields with the default chunk size at the following bounds.

| Bound | Compression ratio |
| --- | ---: |
| Per-field relative 1e-3 | 16.66× |
| Group-minimum relative 1e-3 | 12.39× |
| Group-minimum relative 1e-4 | 5.42× |
| Group-minimum relative 1e-5 | 3.48× |

Positions-only compression at absolute bound 0.25 reached 204.08× with the
default chunk size and 205.64× with 268,435,456-particle chunks. The ratios
include file metadata.
