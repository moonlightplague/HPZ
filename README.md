# HPZ

HPZ is a GPU error-bounded compressor for HACC particle snapshots. It compresses
positions alone or all six fields `x y z vx vy vz`. Decompression emits rows in
codec order.

## Installation

Use Linux, a CUDA-capable NVIDIA GPU, CUDA 12.8 or newer, a C++17 compiler,
and CMake 3.24 or newer.

This branch writes HPZ v2 archives. The reader also accepts v1 archives, ignoring
their legacy directory trailer. Neither path checks payload integrity. Use an
external integrity check if silent storage or transmission errors are a concern.
Older v1 readers cannot open v2 archives.

Run these commands from the repository root.
The example targets an RTX 5090. Set `CMAKE_CUDA_ARCHITECTURES` for your GPU and
adjust the `nvcc` path for your CUDA installation.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
```

## Quick start

Place the six equally sized float32 files `xx.f32`, `yy.f32`, `zz.f32`,
`vx.f32`, `vy.f32`, and `vz.f32` in the input directory. This example
compresses the snapshot at a per-field relative bound of `0.001`, then
decompresses it and verifies the result against the source.

```sh
build/hpz -x -i path/to/hacc-snapshot -o particles.hpz -m rel -e 0.001
build/hpz -d -i particles.hpz -o decoded-particles -v path/to/hacc-snapshot
```

- [CLI and C++ API](docs/usage.md)
- [Compression method and HPZ v2 format](docs/method.md)
- [Validation and benchmarks](docs/validation.md)
