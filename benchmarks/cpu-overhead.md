# HPZ CPU overhead on HACC medium

On 280,953,867 particles, HPZ HIGH at relative `1e-3` produced the same
407,985,110-byte file (16.5273×) before and after optimization. With one
stream and device arrays, compression used **60.1% less CPU time** and
decompression used **78.5% less**. GPU kernel throughput stayed within 0.4%
of the baseline on this workload. The largest savings came from eliminating
host copies and temporary storage.

[Raw measurements and verification results](results/hacc-cpu-overhead.json)
include individual samples, profiler timings, compressed file hashes and
per-field errors. The measurements cover HPZ `b66433c` (the codec from
`32b6d15` plus benchmark timers) and `5c81da0`.

## Baseline CPU costs

HPZ runs range reduction, quantization, sorting, run-length coding, entropy
coding and reconstruction on the GPU. Both public APIs still exchange the
compressed file through host memory. Even with the original fields and the
reconstructed arrays on the GPU, HPZ must assemble, checksum, parse and
transfer that file.

In a separate diagnostic run with 33,554,432 particles and six fields,
linker wrappers timed selected calls with the calling thread's CPU clock.
The table gives median milliseconds across nine runs. Each row is measured
independently. The wrappers cover calls made by the executable and static
HPZ library, excluding internal calls in dynamically linked libraries.

| CPU work | Compress | Decompress |
|---|---:|---:|
| Whole process | 127.52 | 38.89 |
| Host memcpy | 23.50 | 3.42 |
| Host memmove | 52.56 | 0.00 |
| Host memset | 16.11 | 16.25 |
| Sized delete for allocations of at least 4 KiB | 10.07 | 2.69 |
| zlib CRC32 | 10.85 | 11.02 |
| CUDA asynchronous copy calls | 9.03 | 4.44 |
| CUDA stream synchronization | 2.59 | 0.38 |
| CUDA asynchronous allocation and release | 1.24 | 0.32 |

- **File assembly.** Each encoder downloaded payloads into initialized host
  vectors. Appending them to a growing byte vector copied data again and
  repeatedly moved the preceding streams. Token selection could discard
  a payload after downloading it. Decode allocated and copied word vectors
  before uploading the same bytes back to the device.
- **Host fields.** The three-stream path allocated pinned buffers per call,
  resized them as needed and copied between those and the caller's arrays.
  For 100,663,296 particles, pinned allocation and release alone consumed
  1,323 of 1,966 CPU ms on encode and 1,225 of 1,663 on decode. These are
  five-run diagnostic medians. The range pass and encoding still read host
  inputs separately when the bounds require a global range.
- **Control and validation.** HPZ reads back sizes and status, prepares
  metadata, builds optional token codebooks, validates checksums and stream
  lengths, computes offsets, and checks kernel errors. CUDA calls can spend
  CPU time waiting. CPU, kernel and elapsed time overlap.
- **CLI costs.** The CLI also maps inputs, splits interleaved records when
  requested, allocates output arrays and writes files. Optional verification
  rebuilds codec order and compares against the original rows. Resident
  timings exclude all of these steps.

### GPZ reference

GPZ `27be4e6` used **0.53 CPU ms to compress and 0.48 to decompress** the
same 33,554,432 XYZ rows at absolute 0.25. A separate CUDA 12.8 harness used
`CudaWarpCompress` with float32, segment size 1, no nvCOMP, preallocated
device arrays, five warm-ups and nine measured calls per direction. Input
restoration, file I/O and transfers of raw arrays were outside the timers.
The compressed result occupied 8,483,896 bytes on the GPU. GPZ has no
equivalent six-field path in this checkout.

GPZ samples ranges on the GPU, reads extrema, chooses segment parameters,
writes the header and reads the final offsets. Decode reads the header,
launches reconstruction and synchronizes. Synchronous CUDA copies used
0.385 ms on encode, device synchronization used 0.360 ms on decode, and
GPU allocation and release used 0.092 and 0.082 ms respectively. GPZ's
device-resident output makes these timings unsuitable as a direct comparison
with HPZ's checksummed host file. No GPZ source was changed.

## What changed

1. Keep encoded payloads on their producing CUDA streams until the output
   offsets are known. Reserve file capacity using the first chunk, then
   download selected words directly to their final positions. Decode uploads
   validated byte ranges from the input file, including unaligned payloads.
   On the token prefix, device-to-host traffic fell from 110.04 to 65.78 MB.
2. Transfer fields directly using the caller's buffers and let CUDA handle
   pageable memory. The CUDA streams and per-stream device input buffers
   remain. Callers can provide pinned arrays for asynchronous copies.
3. Write 16-bit Golomb and token sizes on the GPU. The velocity writer
   produces four size tables using differences of the scanned offsets.
   This replaces a download of 28 bytes per slice and four CPU loops with
   8 bytes per slice, using the existing kernel launch. It adds three small
   copies per multiset chunk. On the full snapshot encode, the number of
   device-to-host copies rose from 190 to 217 while total bytes fell from
   413.66 to 407.98 MB.
4. Use libdeflate for IEEE CRC32 if its shared CMake target is available.
   The checksum covers the assembled host chunk, including metadata.
   Keeping this pass on the host avoids a new GPU pass or a second upload
   of the final file. The zlib fallback preserves the same checksum.

A separate 15-run test on the six-field prefix isolated the changes. Direct
transfers and capacity planning alone (`aee572d`) used 48.32 / 16.13 CPU ms
for encode / decode. With GPU size tables and zlib, the figures were
48.33 / 16.06 ms. With libdeflate they were 40.59 / 8.41 ms. The GPU metadata
change reduced traffic, with negligible independent CPU savings here.

## Before and after

All times below are median milliseconds per API call. Arrows go from baseline
to optimized. The first five rows use a 33,554,432-row prefix, one stream,
device arrays and nine repetitions. The larger cases use five repetitions.
Unless labeled otherwise, each case uses six fields, HIGH, Golomb, relative
`1e-3` and the default 33,554,432-row chunks. The ratio includes the entire
HPZ file and was unchanged in every sample.

| Case | Ratio | Encode CPU | Decode CPU | Encode wall | Decode wall |
|---|---:|---:|---:|---:|---:|
| XYZ abs 0.25 | 190.6502× | 7.19 → 4.00 | 1.28 → 0.84 | 7.14 → 4.00 | 1.28 → 0.84 |
| Six fields | 12.0412× | 128.21 → 42.18 | 39.01 → 9.07 | 128.19 → 42.15 | 39.01 → 9.03 |
| FAST | 11.1868× | 142.49 → 44.63 | 41.31 → 9.32 | 142.48 → 44.62 | 41.28 → 9.30 |
| Token | 12.4624× | 129.46 → 43.13 | 40.55 → 12.01 | 129.43 → 43.13 | 40.50 → 12.01 |
| Relative 1e-4 | 5.3899× | 253.23 → 88.51 | 106.97 → 17.33 | 253.11 → 88.47 | 106.91 → 17.33 |
| Host 100,663,296 rows, 3 streams | 13.5172× | 2038.95 → 386.13 | 1703.21 → 144.96 | 1820.71 → 328.75 | 1432.54 → 127.58 |
| Full device, 1 stream | 16.5273× | 674.26 → 269.29 | 257.10 → 55.29 | 675.60 → 269.20 | 258.02 → 55.24 |
| Full device, 3 streams | 16.5273× | 859.24 → 334.15 | 436.91 → 72.41 | 609.01 → 281.98 | 244.81 → 31.66 |
| Full host, 3 streams | 16.5273× | 3068.84 → 843.47 | 2355.04 → 394.40 | 2315.46 → 748.18 | 1676.65 → 328.85 |

### GPU throughput

These rates divide uncompressed bytes by median summed kernel time in
single-stream Nsight Systems traces. They exclude copies and CPU gaps.
The full case uses seven runs. Prefix cases use nine.

| Case | Encode GB/s | Decode GB/s |
|---|---:|---:|
| XYZ abs 0.25 | 243.23 → 243.52 | 1086.89 → 1071.68 |
| Six fields | 132.87 → 132.98 | 472.57 → 473.41 |
| FAST | 108.65 → 108.61 | 454.65 → 454.98 |
| Token | 119.49 → 119.58 | 190.29 → 190.80 |
| Relative 1e-4 | 75.41 → 75.66 | 276.93 → 276.87 |
| Full six fields | 142.73 → 143.18 | 487.42 → 487.71 |

The largest apparent drop was 1.4% in the short XYZ decode trace. In a
51-run repeat, XYZ decode measured 1072.41 → 1073.14 GB/s and encode
243.24 → 243.39 GB/s. The small differences are consistent with timing
variation. The GPUs were shared intermittently, so these runs cannot rule
out small regressions on other hardware or under different loads.

## Validation and limits

- The five prefix configurations and full six-field HIGH file matched the
  baseline byte for byte using `cmp`. Order-aware verification found zero
  over-bound values in every field. Full-file SHA-256 was
  `de5b74cb9247d2a38724d415dad0acbb55978222de7d7dc1b83827f44b79b26e`.
- Both the libdeflate and zlib builds passed CTest. The optimized build
  passed all 16 HACC golden cases and Compute Sanitizer memcheck reported
  zero errors on the regression suite. Tests cover unaligned token payloads
  and reuse of a CUDA stream while previous chunks are being assembled.
- Encoded payloads stay in device memory longer. Peak device usage can
  increase with multiple chunks in flight. The existing single-stream retry
  still handles parallel CUDA allocation failures. Capacity planning can
  reserve extra host address space when the first chunk compresses poorly.
- CPU time still includes output vector initialization, CUDA calls, metadata,
  integrity checks and host transfers. One stream often consumes close to
  one CPU core for a shorter time. Parallel workers can use more than one.
  Pageable host transfers can block. Applications that already have pinned
  buffers can pass them directly.

## Reproduction

Runs used an AMD Ryzen Threadripper PRO 7985WX, GeForce RTX 5090, CUDA 12.8,
GCC 13.3, zlib 1.3, libdeflate 1.19 and Nsight Systems 2026.4.1 on Linux.
The paired HPZ runs selected physical GPU 1. Diagnostic probes used GPU 0
or 1. Benchmark one revision at a time using the same dataset and device.

```sh
export CUDA_VISIBLE_DEVICES=1
data=data/EXASKY-HACC-data-medium-size
cmake -S . -B build -DHPZ_BUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j 4
ctest --test-dir build --output-on-failure
python3 tests/hacc_golden.py build/hpz "$data" --six-fields
compute-sanitizer --tool memcheck --error-exitcode=7 build/hpz_tests tests/packed-k-v1.hpz
build/hpz_bench "$data" 33554432 6 rel 0.001 high golomb 0 9 device 1
build/hpz_bench "$data" 280953867 6 rel 0.001 high golomb 0 5 device 1
build/hpz_bench "$data" 280953867 6 rel 0.001 high golomb 0 5 host 3
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o full \
  build/hpz_bench "$data" 280953867 6 rel 0.001 high golomb 0 7 device 1
python3 benchmarks/kernel_times.py full.sqlite --raw-bytes 6742892808
```

The benchmark warms up once. It records process CPU time across workers
with `CLOCK_PROCESS_CPUTIME_ID`, elapsed time with `steady_clock` and device
API spans with CUDA events. The JSON stores the first two metrics from
unprofiled runs and the kernel measurements from separate traces. The
`six_field_stages` keys `prior`, `fallback` and `new` correspond to the three
15-run configurations above. Use `-DCMAKE_DISABLE_FIND_PACKAGE_libdeflate=ON`
for the fallback build.
