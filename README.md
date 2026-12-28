# HPZ

HPZ is a GPU error-bounded compressor for HACC particle snapshots. It compresses
positions alone or all six fields `x y z vx vy vz`. Decompression emits rows in
codec order.

## Installation

Use Linux, a CUDA-capable NVIDIA GPU, CUDA 12.8 or newer, a C++17 compiler,
CMake 3.24 or newer, and zlib. CMake uses the optional libdeflate shared library
for CRC32 when its CMake package is installed. On Linux, it also detects the
libdeflate runtime library (`libdeflate.so.0`) when only the runtime package is
installed. CMake reports the selected CRC32 implementation during configuration.
Set `-DCMAKE_DISABLE_FIND_PACKAGE_libdeflate=ON` to use zlib for CRC32.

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
- [Compression method and HPZ v1 format](docs/method.md)
- [Validation and benchmarks](docs/validation.md)
