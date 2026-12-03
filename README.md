# HPZ

HPZ is a GPU error-bounded compressor for HACC particle snapshots. It compresses
all six fields `x y z vx vy vz` or positions alone. HIGH mode sorts each chunk
globally, and FAST mode sorts smaller tiles within each chunk. Both emit rows
in codec order.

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

Use `--fast` for throughput-oriented compression. The default tile size is 4096
particles. Use `--tile 1024`, `--tile 2048`, or `--tile 4096` to adjust it.
FAST decoding and `-v` verification use the stored tile order.

```sh
build/hpz -x -i path/to/hacc-positions -o fast.hpz --pos-only --fast -m abs -e 0.25
build/hpz -d -i fast.hpz -o decoded-fast -v path/to/hacc-positions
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
268,435,456. Chunks share a global quantization grid and run on up to three CUDA
streams by default. Multiple streams use pinned staging to overlap host
transfers with GPU work. Set `--streams N` to change concurrency and
`--device N` to select the GPU. HPZ retries with one stream if a parallel CUDA
allocation fails.

The K scheme uses Hilbert-key multisets when the composite key fits in 64 bits.
Each particle superblock of up to 1,024 rows has separate slices for its first
velocity residuals and its gaps. The L scheme uses Lorenzo residuals for wider
keys. The reader also accepts the packed K streams written by M2.

The C++ API is in [hpz.hpp](include/hpz/hpz.hpp). Set
`Options::positions_only = true` to encode positions alone. The API accepts
host or device input and can decode into host or device arrays. Call `inspect`
for the file's row and chunk counts, or `decompress_chunk` to read one chunk into
host arrays. Allocate up to the compression chunk size per field for a single
chunk output. `decompress_verified` verifies against the original fields and
writes the decoded result to host arrays. Set `Options::streams` for compression
or pass the stream count to the decode overloads.

### Sliced K records in HPZ v1

Bit 0 at byte offset 19 in a chunk header identifies sliced K streams. Each of the
four velocity stream headers carries a trailing little-endian `u32` giving the
total number of code bytes. Their superblock count is `ceil(n / 1024)`.
The decoder derives the code count of each slice from the position run-start
flags. A partial warp encodes only the values present, and the payload is
padded to a 32-bit word boundary. The position and L stream layouts retain
their original v1 encoding.

### FAST records in HPZ v1

FAST sets mode byte 18 to 1 and stores the tile size at byte offset 20 in the
chunk header. The two position stream headers each carry a trailing
little-endian `u32` code-byte count. Each tile starts a position run superblock,
and an additional `u16` run count per superblock follows the particle totals.
Velocity slices use the same layout as HIGH. The FAST tile kernel quantizes,
sorts, encodes positions, and plans the K velocity slices before stream
compaction.

### Optional token entropy coding

```sh
build/hpz -x -i path/to/hacc-snapshot -o particles.hpz -m rel -e 0.001 --entropy token
build/hpz -d -i particles.hpz -o decoded -v path/to/hacc-snapshot --stats verification.json
```

Golomb coding is the default. Token mode tries canonical Huffman coding on
HIGH position streams and K velocity gaps. The encoder keeps the smaller
representation per stream after counting table bytes and padding. Gap tables
are conditioned on segment length. The decoder reads both representations
from the file metadata.

In v1, chunk flag bit 1 at byte offset 19 enables a token stream mask at byte
offset 125. Bits 0, 1, and 5 select cell deltas, run counts, and velocity gaps.
A token stream stores 252 one-byte canonical code lengths per table in its
code region. Position streams use one table. Gap streams use nine tables,
indexed by the segment-length bit count capped at ten, minus two. Payload
symbols store the Huffman token followed by the remaining low bits, and each
slice ends at a 32-bit word boundary.

At per-field relative bound `1e-3`, token coding raised full-snapshot HACC
compression from **16.53× to 17.21×** with every value within bounds. See the
[M5 benchmark and science report](benchmarks/README.md) for speed, PSNR, and
power-spectrum results.

## HACC regression checks

Run the following against the SDRBench HACC medium snapshot to check the v1
chunk and stream hashes for the first 1 million and 4 million particles.
Position-only and L streams match the prototype, and the sliced K streams have
their own fixtures.

```sh
python3 tests/hacc_golden.py build/hpz path/to/EXASKY-HACC-data-medium-size --six-fields
```

The full 280,953,867-particle snapshot passed strict, order-aware verification
for all six fields with the default chunk size at the following bounds.

| Bound | Compression ratio |
| --- | ---: |
| Per-field relative 1e-3 | 16.53× |
| Group-minimum relative 1e-3 | 12.33× |
| Group-minimum relative 1e-4 | 5.42× |
| Group-minimum relative 1e-5 | 3.48× |

Positions-only compression at absolute bound 0.25 reached 204.08× with the
default chunk size and 205.64× with 268,435,456-particle chunks. The ratios
include file metadata.

### CUDA kernel throughput

Nsight Systems measured the first 33,554,432 HACC rows at per-field relative
bound 1e-3 with device-resident input and output on a shared RTX 5090. The rates
divide the raw six-field size by the median sum of GPU kernel times across five
samples. Host processing and transfers add time to API calls.

| Implementation | Compress | Decompress |
| --- | ---: | ---: |
| M2 packed K | 108.0 GB/s | 264.6 GB/s |
| M3 sliced K | 125.9 GB/s | 477.8 GB/s |

The idle-GPU acceptance run for 130 GB/s compression and 500 GB/s decompression
is pending.

### FAST validation

On the full HACC medium snapshot, FAST with 4,096-particle tiles passed
order-aware verification at all bounds below.

| Fields and bound | Compression ratio |
| --- | ---: |
| Positions, absolute 0.25 | 120.54× |
| Positions, absolute 0.25, supplied simulation box | 117.46× |
| Positions, absolute 0.025 | 15.13× |
| Six fields, per-field relative 1e-3 | 14.71× |
| Six fields, per-field relative 1e-4 | 5.90× |

At absolute bound 0.25, positions-only FAST reached **393.0 GB/s** with range
measurement and **519.3 GB/s** with the supplied simulation box
`0,64,0,256,0,256`. These are device-resident kernel rates from five
Nsight Systems samples on the first 33,554,432 rows on a shared RTX 5090.
