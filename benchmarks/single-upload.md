# Single-upload compression on HACC medium

On all 280,953,867 particles, the default six-field FAST path uploaded **6.28 GiB**
of raw data, down from **12.56 GiB**. Median compression time fell **23.8%**.
All four compressed files matched the baseline byte for byte.

| Host input | Baseline ms | Updated ms | Baseline GB/s | Updated GB/s | Raw upload GiB, before → after |
|---|---:|---:|---:|---:|---:|
| Six fields, FAST | 732.35 | 557.80 | 9.21 | 12.09 | 12.56 → 6.28 |
| Six fields, HIGH | 719.26 | 548.51 | 9.37 | 12.29 | 12.56 → 6.28 |
| XYZ, HIGH | 282.32 | 182.74 | 11.94 | 18.45 | 6.28 → 3.14 |
| XYZ, FAST | 174.76 | 166.94 | 19.29 | 20.20 | 3.14 → 3.14 |

FAST XYZ already used a CPU scan and a single upload. Treat its timing
difference as run variation. GB/s uses uncompressed decimal bytes per second.
[Raw samples, transfer counts and file hashes](results/hacc-single-upload.json)
cover baseline `8e58136` and updated `75a2402`.

## Transfers and memory

The updated encoder keeps the input in GPU global memory through range
reduction and encoding when it fits in half the free VRAM. This trades
additional GPU memory for fewer uploads. The full six-field snapshot uses
6.28 GiB of input storage, compared with up to 2.25 GiB for three streamed
chunks. Both paths require additional encoder workspace.

A separate diagnostic forced the streaming path by returning zero free
bytes from a linker wrapper for `cudaMemGetInfo`. Five measured runs after
warm-up gave median times of **522.32 ms** for FAST and **496.21 ms** for
HIGH with six fields. The parallel CPU scan and streamed uploads reduced
wall time on this 64-core host but raised process CPU time to 986.48 and
954.67 ms, respectively, compared with 608.61 and 605.62 ms for GPU
residency. Both paths uploaded the raw data once and produced identical
files. Allocation failures after a transfer can cause a retry.

Token selection now skips downloads of unused Golomb metadata. Six-field
FAST downloads fell from 449,918,567 bytes in 208 calls to 442,225,736
bytes in 190 calls. HIGH downloads fell from 402,974,870 bytes in 298 calls
to 391,839,939 bytes in 244 calls. The API still returns a compressed host file.

## Measurement

Both builds used Release mode, CUDA 12.8, architecture 120 and libdeflate
on the same RTX 5090 and AMD Ryzen Threadripper PRO 7985WX. Compression
timers include range measurement, transfers, encoding, file assembly and
checksums. They exclude disk I/O and decompression. Each build ran two
batches of five samples per case, each with one warm-up. The repeat batch
reversed the build order. The table reports medians of the ten samples.

Build both revisions with `-DHPZ_BUILD_BENCHMARKS=ON`. For each build,
run the following commands twice, reversing build order on the second pass.

```sh
for fields in 6 3; do
    for mode in fast high; do
        build/hpz_bench data/EXASKY-HACC-data-medium-size 280953867 \
            "$fields" rel 1e-3 "$mode" token 0 5 host 3
    done
done
```

Separate untimed runs counted calls and bytes with a linker wrapper around
`cudaMemcpyAsync` during `hpz::compress` and compared files with `cmp`.
An independent Nsight Systems trace of the first 33,554,432 rows confirmed
that FAST made six 128 MiB uploads, down from twelve. The transfer regression
test checks the source address of raw uploads and simulates limited memory
and a failed allocation. Both CTest cases and all 16 HACC golden cases passed.
