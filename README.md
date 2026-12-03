# HPZ

HPZ is a GPU error-bounded compressor for HACC particle snapshots. The M1
release supports positions `x y z` in HIGH mode. Each chunk uses one global
Morton sort and emits rows in codec order.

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

## Compress and decompress positions

```sh
build/hpz -x -i path/to/hacc-positions -o particles.hpz --pos-only -m abs -e 0.25
build/hpz -d -i particles.hpz -o decoded-positions
```

The input can be a directory with equally sized `xx.f32`, `yy.f32`, and
`zz.f32` files or a binary file of interleaved XYZ triples. The decoder writes
the three separate float32 files.

`-m abs` applies the bound to each axis. `-m rel` scales it by each axis's
global range, and `-m rel-min` scales it by the smallest global position range.
Use `--domain loX,hiX,loY,hiY,loZ,hiZ` to supply grid bounds and skip range
measurement in absolute mode. The encoder checks that each input row is in the
domain and that its reconstruction satisfies the requested error bound.

The default chunk size is 33,554,432 particles. `--chunk` accepts 1,048,576 to
268,435,456. Chunks are processed serially with a shared grid. Set
`--device N` to select the CUDA device. The encoder supports finite values and
reports an error when the grid cannot meet the bound. Exact constant axes are
supported with a zero bound. Lossless exceptions are part of M2.

The C++ API is in [hpz.hpp](include/hpz/hpz.hpp). Set
`Options::positions_only = true` when calling `compress`. The API accepts host
or device input and can decode into host or device arrays. Call `inspect` for
the file's row and chunk counts, or `decompress_chunk` to read one chunk into
host arrays. Allocate up to the compression chunk size for each position
output when reading a single chunk.

## HACC regression checks

Run the following against the SDRBench HACC medium snapshot. It checks the v1
chunk hashes and the reference prototype's stream hashes for the first 1 million
and 4 million particles at the five M1 test bounds.

```sh
python3 tests/hacc_golden.py build/hpz path/to/EXASKY-HACC-data-medium-size
```

The full 280,953,867-particle snapshot reached 204.08× compression at absolute
bound 0.25 with the default chunk size, and 205.64× with 268,435,456-particle
chunks. Both ratios include the file metadata.
