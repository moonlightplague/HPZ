# HPZ FAST, XnYGZip and GPZ on three particle datasets

The benchmark compares XYZ compression across four relative error targets per
coordinate. Each codec receives the full float32 positions in the dataset's
original order. The targets are `1e-2`, `1e-3`, `1e-4` and `1e-5` times the
original range of each axis.

- **HPZ FAST** produced the smallest output in all 12 dataset–target pairs and
  met every coordinate bound. At `1e-3` on HM1, it achieved 29.90× compression
  at 19.31 GB/s host-to-host. XnYGZip achieved 11.61× at 11.12 GB/s on that run.
- **XnYGZip** met every coordinate bound and delivered the highest PSNR at each
  of the four requested targets on all three datasets.
- **GPZ** led CUDA kernel throughput in eight of 12 pairs and host-to-host
  throughput in five. Each GPZ run exceeded the target on all three axes, with
  a worst overshoot of 0.52% of the requested bound. HPZ FAST led the other
  seven host-to-host measurements.

| Dataset | Source | Points | XYZ bytes | XYZ ranges (rounded) |
|:---|:---|---:|---:|:---|
| HACC | `data/EXASKY-HACC-data-medium-size` | 280,953,867 | 3,371,446,404 | 64, 256, 256 |
| HyperMillennium HM1 | `data/new_data/snapshot_7` | 531,441,000 | 6,377,292,000 | 121.5, 121.5, 121.5 |
| EXAALT | `data/SDRBENCH-EXAALT-2869440` | 2,869,440 | 34,433,280 | 69.4915, 73.2408, 51.8184 |

HM1 uses all 32 nonempty partitions of snapshot 7 at redshift 6.550993 in rank
order. The export converts native integer coordinates to float32 Mpc/h using
the 121.5 Mpc/h periodic box and native box length of 2,131,203,619. It adds up to
`3.82e-6` Mpc/h of rounding error. The error checks use the exported values.
The benchmark uses positions only across all three datasets, so the HM1 export
omits velocities and particle IDs.

## Bitrate and reconstruction quality

![Bitrate versus XYZ PSNR across four error targets on HACC, HM1 and EXAALT.](figures/xyz-suite-quality.png)

## Compression throughput

![GPU compression rate by codec, dataset and error target.](figures/xyz-suite-gpu.png)

![Host-to-host compression rate by codec, dataset and error target.](figures/xyz-suite-total.png)

## Results

### HACC

| Relative target | Codec | Compressed bytes | Total CR (×) | Bitrate (bits/point) | PSNR (dB) | GPU encode (GB/s) | Host-to-host (GB/s) | Fields over target |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1e-2 | HPZ FAST | 9,417,250 | 358.01 | 0.2682 | 44.76 | 974.5 | 21.90 | None |
| 1e-2 | XnYGZip | 11,148,360 | 302.42 | 0.3174 | 49.12 | 944.1 | 17.00 | None |
| 1e-2 | GPZ | 76,414,930 | 44.12 | 2.1759 | 42.78 | 1468.3 | 15.74 | x, y, z |
| 1e-3 | HPZ FAST | 65,441,934 | 51.52 | 1.8634 | 64.77 | 722.4 | 20.46 | None |
| 1e-3 | XnYGZip | 103,338,239 | 32.63 | 2.9425 | 68.03 | 770.6 | 13.10 | None |
| 1e-3 | GPZ | 149,473,798 | 22.56 | 4.2562 | 64.99 | 1297.4 | 12.85 | x, y, z |
| 1e-4 | HPZ FAST | 304,673,460 | 11.07 | 8.6754 | 84.78 | 457.1 | 14.70 | None |
| 1e-4 | XnYGZip | 404,184,480 | 8.34 | 11.5089 | 88.00 | 278.1 | 8.75 | None |
| 1e-4 | GPZ | 557,195,506 | 6.05 | 15.8658 | 84.77 | 924.4 | 7.98 | x, y, z |
| 1e-5 | HPZ FAST | 641,393,024 | 5.26 | 18.2633 | 104.88 | 424.6 | 9.52 | None |
| 1e-5 | XnYGZip | 745,384,824 | 4.52 | 21.2244 | 108.00 | 253.5 | 6.34 | None |
| 1e-5 | GPZ | 815,359,926 | 4.13 | 23.2169 | 104.76 | 630.5 | 6.47 | x, y, z |

### HM1

| Relative target | Codec | Compressed bytes | Total CR (×) | Bitrate (bits/point) | PSNR (dB) | GPU encode (GB/s) | Host-to-host (GB/s) | Fields over target |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1e-2 | HPZ FAST | 24,918,914 | 255.92 | 0.3751 | 44.77 | 956.6 | 21.80 | None |
| 1e-2 | XnYGZip | 47,595,236 | 133.99 | 0.7165 | 48.09 | 817.5 | 18.72 | None |
| 1e-2 | GPZ | 234,677,536 | 27.17 | 3.5327 | 44.46 | 1220.2 | 16.01 | x, y, z |
| 1e-3 | HPZ FAST | 213,299,364 | 29.90 | 3.2109 | 64.77 | 643.9 | 19.31 | None |
| 1e-3 | XnYGZip | 549,080,872 | 11.61 | 8.2655 | 68.00 | 353.9 | 11.12 | None |
| 1e-3 | GPZ | 515,385,460 | 12.37 | 7.7583 | 64.74 | 780.6 | 11.87 | x, y, z |
| 1e-4 | HPZ FAST | 827,158,022 | 7.71 | 12.4515 | 84.78 | 452.9 | 7.93 | None |
| 1e-4 | XnYGZip | 1,198,789,416 | 5.32 | 18.0459 | 88.00 | 562.0 | 7.72 | None |
| 1e-4 | GPZ | 1,144,406,684 | 5.57 | 17.2272 | 84.76 | 671.8 | 8.04 | x, y, z |
| 1e-5 | HPZ FAST | 1,484,977,660 | 4.29 | 22.3540 | 104.88 | 433.9 | 8.45 | None |
| 1e-5 | XnYGZip | 2,236,619,025 | 2.85 | 33.6687 | 108.00 | 282.4 | 5.10 | None |
| 1e-5 | GPZ | 2,522,996,784 | 2.53 | 37.9797 | 104.76 | 366.9 | 4.76 | x, y, z |

### EXAALT

| Relative target | Codec | Compressed bytes | Total CR (×) | Bitrate (bits/point) | PSNR (dB) | GPU encode (GB/s) | Host-to-host (GB/s) | Fields over target |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1e-2 | HPZ FAST | 1,863,870 | 18.47 | 5.1965 | 44.77 | 486.0 | 10.67 | None |
| 1e-2 | XnYGZip | 2,923,206 | 11.78 | 8.1499 | 48.01 | 404.4 | 9.53 | None |
| 1e-2 | GPZ | 3,088,889 | 11.15 | 8.6118 | 44.76 | 565.4 | 11.09 | x, y, z |
| 1e-3 | HPZ FAST | 5,294,942 | 6.50 | 14.7623 | 64.78 | 489.3 | 10.16 | None |
| 1e-3 | XnYGZip | 6,258,815 | 5.50 | 17.4496 | 68.00 | 296.8 | 8.91 | None |
| 1e-3 | GPZ | 7,356,101 | 4.68 | 20.5088 | 64.76 | 320.7 | 10.19 | x, y, z |
| 1e-4 | HPZ FAST | 8,864,338 | 3.88 | 24.7138 | 84.78 | 420.7 | 8.72 | None |
| 1e-4 | XnYGZip | 9,808,712 | 3.51 | 27.3467 | 88.00 | 128.3 | 8.33 | None |
| 1e-4 | GPZ | 11,072,125 | 3.11 | 30.8691 | 84.76 | 323.7 | 9.42 | x, y, z |
| 1e-5 | HPZ FAST | 12,451,978 | 2.77 | 34.7161 | 104.86 | 384.3 | 7.83 | None |
| 1e-5 | XnYGZip | 13,383,063 | 2.57 | 37.3120 | 108.00 | 117.1 | 8.01 | None |
| 1e-5 | GPZ | 14,303,141 | 2.41 | 39.8772 | 104.76 | 250.0 | 8.74 | x, y, z |

## Reading the measurements

- **Storage.** Bitrate is `8B/N` bits per XYZ point and compression ratio is
  `12N/B`, where `N` is the number of points and `B` includes the codec header,
  size tables, payload and any inverse-scaling manifest.
- **Quality.** XYZ PSNR is `10 log10(N × (range_x² + range_y² + range_z²) / (SSE_x + SSE_y + SSE_z))`.
  Each SSE sums squared errors on matched original and decoded coordinates in
  original units. The tables list every axis whose maximum absolute error
  exceeded the requested bound, using the original axis range and zero tolerance.
- **GPU throughput.** Nsight Systems measured the union of active CUDA kernel
  intervals across a separate series of profiled encodes. Concurrent kernels
  count once. This measurement excludes host work and data transfer time.
- **Host-to-host throughput.** Wall time starts with the original float32
  columns in pageable host RAM and ends with synchronized compressed bytes and
  decoding metadata in host RAM. It includes range scans, scaling, CPU work,
  allocations and transfers. Both timings exclude file I/O, decoding and
  verification. Rates use `12N` raw bytes and the median of five runs after
  one warm-up. Graph whiskers show the minimum and maximum rates.

## Codec settings and verification

- **HPZ FAST** uses the encoder introduced in `4a03ab5`, with 1,024-point
  tiles, Golomb coding, 33,554,432-point chunks, three streams and libdeflate
  CRC32. Compression takes the original data and derives relative bounds per
  axis. The order-aware decoder provides error statistics.
- **XnYGZip** at `80fe1ac` uses its default search, 1,024-point blocks and
  full-snapshot sampling. It interprets the supplied bound as a Euclidean
  radius in scaled space. The upstream verifier matches the decoded lattice
  points, exceptions and lossless blocks to the input.
- **GPZ** at `27be4e6` uses 3-D float32 compression without nvCOMP and
  segment sizes 2, 2, 32 and 64 for the four successive targets. The axis
  bound is rounded down to float32. Verification reproduces the stable segment
  order and lane order of each tile, including its partial tail. A build-local
  [decoder patch](xyz/gpz-decoder.patch) fixes an off-by-one loop that otherwise
  stops EXAALT verification. Compute Sanitizer reported zero memory errors in
  the patched EXAALT run at the four targets. The timed encoder uses upstream
  source.
- **Single-bound adapter.** GPZ and XnYGZip use a 16-thread OpenMP adapter to
  scan the float32 inputs and map the axis targets to one tolerance. HACC Y
  and Z have exactly four times the X range and are divided by four. EXAALT Y
  and Z are scaled to the X range using the measured span ratios. HM1 spans
  round to the same float32 value, so the adapter uses the smallest original
  span directly. Verification restores the original coordinate units before
  calculating errors.

## Reproduce the benchmark

The December 20, 2026 runs used GPU 0 on an NVIDIA GeForce RTX 5090 with an
AMD Threadripper PRO 7985WX, driver 595.71.05, CUDA 12.8, GCC 13.3 and Nsight
Systems 2026.4.1. The codecs ran sequentially. GPU utilization sampled before
each run was 0%.

Use the GPZ and XnYGZip revisions above in sibling checkouts or set `GPZ_DIR`
and `XNYGZIP_DIR`. Run these commands from the HPZ root with NumPy and
Matplotlib available.

```sh
bash benchmarks/xyz/build.sh
python3 benchmarks/hypermillennium.py data/new_data/snapshot_7/cfg_7.0 build/xyz/HM1 \
  --box-int 2131203619 --positions-only
CUDA_VISIBLE_DEVICES=0 bash benchmarks/xyz/suite.sh
python3 benchmarks/xyz/plot_suite.py
```

The HM1 export command creates `build/xyz/HM1` on the first run. The suite
prints the tables and writes the [raw samples](results/xyz-suite.json),
including per-axis errors, wall times, kernel durations and transfer volumes.
The plotting script reads that JSON directly.
