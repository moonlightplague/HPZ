# Validation and benchmarks

Run these commands from the repository root.

## Build tests

Use CTest to run the GPU tests after [building HPZ](../README.md#installation).

```sh
ctest --test-dir build --output-on-failure
```

## HACC regression checks

Run the following against the SDRBench HACC medium snapshot to check the original v1-compatible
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

## CUDA kernel throughput

The research prototype used CUDA 12.8 and its bundled CUB 2.7.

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

## FAST validation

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

## Token entropy results

At per-field relative bound `1e-3`, token coding raised full-snapshot HACC
compression from **16.53× to 17.21×** with every value within bounds. The
[benchmark and science report](../benchmarks/README.md) covers speed, PSNR,
power spectra, and the full HACC and HyperMillennium matrices.

The Linux transfer test exercises full staging, a constrained memory budget,
and an injected allocation failure. It compares each archive to the GPU scan
result and checks that extrema and Huffman tables stay on the device. The
legacy fixture test changes a v1 directory trailer and checks that decoding
still matches the original. Truncated records, unknown versions, malformed
selectors and invalid token lengths must still fail.

Run the cross-version check with the two CLI binaries and the HACC medium
dataset. It compares all four chunks in each of eight configurations and
verifies both archives against the original fields using the current reader.

```sh
python3 tests/archive_compat.py path/to/v1/hpz build/hpz path/to/hacc-snapshot
```
