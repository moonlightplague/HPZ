# XYZ benchmark

This suite compares HPZ FAST, XnYGZip and GPZ on three full snapshots.
Each codec receives the same float32 positions in snapshot order. The four
targets are `1e-2`, `1e-3`, `1e-4` and `1e-5` times each axis's range.
Velocities and particle IDs are excluded.

See the [results summary](SUMMARY.md) for comparisons across all four targets.
The [36-row table](results/xyz.csv) gives compression ratio, bitrate, PSNR,
bound violations and throughput for each case. The [raw samples](results/xyz.json)
include the software revisions, GPU, five timings per metric, coordinate
ranges, maximum errors and sums of squared errors.

HPZ FAST produced the smallest archive in every dataset and target pair.
HPZ and XnYGZip met every per-axis bound. **GPZ exceeded all three axis
bounds in each of its 12 cases**, by up to 0.523% of the requested tolerance.
Open markers identify those results in both plots.

## Published run

The December 30, 2026 run used HPZ `dev` at `3d4afa6`. Its `src/` and
`include/` trees match `main` at `ba476ba`. The machine had an AMD
Threadripper PRO 7985WX and a GeForce RTX 5090 (GPU 1) with CUDA 12.8,
driver 595.71.05 and Nsight Systems 2026.4.1. The adapters used 16 OpenMP
threads. The machine was shared. Other GPU activity was observed during
parts of HACC and HM1, so small throughput differences may reflect load.

![XYZ PSNR against bits per point on linear axes](results/quality.png)

![GPU, host-to-host and active kernel throughput in decimal GB/s](results/throughput.png)

## Reproduce

Run from the HPZ root. Use the [HPZ build dependencies](../../README.md#installation),
a C++20 host compiler with OpenMP, Git, GNU patch, Nsight Systems with CUDA
tracing, Python 3.9 or later, NumPy and Matplotlib. The build reads two
external checkouts and makes all local adaptations in the build directory.

| Codec | Checkout | Revision |
| --- | --- | --- |
| XnYGZip | `research/XnYGZip` | [80fe1ac](https://github.com/Karshilov/XnYGZip/tree/80fe1acd87150d27b8b6b70cf0dfe4bbc2b2d969) |
| GPZ | `research/GPZ` | [27be4e6](https://github.com/hpdslab/GPZ/tree/27be4e61c80cdf0e975355ddcc28bb46b8ac4c7d) |

| Dataset | Source | Points |
| --- | --- | ---: |
| HACC | `data/EXASKY-HACC-data-medium-size` | 280,953,867 |
| HyperMillennium HM1 | `data/new_data/snapshot_7` | 531,441,000 |
| EXAALT | `data/SDRBENCH-EXAALT-2869440` | 2,869,440 |

HACC and EXAALT use `xx.f32`, `yy.f32` and `zz.f32`. The runner exports
HM1 in rank order on first use. It converts integer positions to float32
Mpc/h using a 121.5 Mpc/h box and 2,131,203,619 native units. Bounds are
checked against the exported columns. The largest input alone occupies
6.38 GB on the GPU. Leave space for codec work buffers and output as well.

```sh
CUDA_VISIBLE_DEVICES=1 python3 -B benchmarks/run.py
```

The runner defaults to GPU 0, `CUDA_ARCH=120` and
`NVCC=/usr/local/cuda-12.8/bin/nvcc`. Set `GPZ_DIR` or `XNYGZIP_DIR`
to change the checkouts. Set `HACC_DIR`, `EXAALT_DIR` or `HM1_DIR` to
use other directories of full float32 columns. Use `--datasets EXAALT`
for a smaller run. Use `--build PATH` to isolate a run.

The default output is `build/benchmark/results/`. Raw logs, Nsight traces,
the compiled driver and the HM1 export stay under the build directory.
To regenerate the CSV and plots from the published JSON without a GPU, run

```sh
python3 -B benchmarks/run.py --report-only benchmarks/position-only/results/xyz.json
```

## Measurement and verification

Each case has one warm-up and five timed repetitions. Throughput divides
the original XYZ bytes (`12 × points`) by the median duration, in decimal
GB/s. Disk I/O and verification are outside all timed intervals.

- **Host compression and decompression** use separate synchronized wall
  timers. Compression starts with original columns in host memory and ends
  with the complete package ready to write. Decompression starts with
  that package and ends with reconstructed host columns in codec order.
  Both include transfers, CPU work and any required axis scaling.
  The report checks that host and GPU package sizes, maximum errors and
  sums of squared errors agree before computing a single set of quality metrics.
- **GPU compression** starts after the full XYZ range reduction, min/max
  transfer and validation. CUDA events span bound calculation, scaling,
  codec work, CPU and launch gaps, intermediate transfers, metadata and
  final assembly. The stop event follows synchronization of all streams
  with the complete package ready for download. The initial upload and
  final download are excluded. A synchronized wall timer checks this interval.
- **Active kernel compression and decompression** use a separate Nsight
  Systems trace of the host paths. Each sample counts the union of CUDA
  kernel intervals across streams. Overlap counts once. Marker kernels,
  memory copies, launch overhead and gaps between kernels contribute no time.
  These traces include any kernels for range measurement on the host path.
  They measure a different execution path from GPU compression.
- **Quality** uses all package bytes, including headers, tables and scales.
  CR is original bytes divided by package bytes. Bitrate is package bits
  per XYZ point. PSNR in dB is `10 log10(N × sum(range²) / sum(squared error))`
  across all three coordinates. A flagged axis has a maximum absolute error
  above its own requested bound.

HPZ uses FAST, 1,024-point tiles, Golomb coding and 33,554,432-point chunks.
The driver checks the [device archive](../../docs/usage.md#device-input-and-device-archive)
byte for byte against the host writer and verifies the decoded row order.

XnYGZip and GPZ accept one absolute bound. The adapters scale Y and Z on
HACC and EXAALT and store three float64 inverse scales (24 bytes). HM1
uses the smallest range without scaling. XnYGZip uses its upstream chunk
verifier and a 16-bit size table. GPZ uses segments of 2, 2, 32 and 64 in
target order. Its [decoder correction](xyz/gpz-decoder.patch) applies only
to the build-local copy. The encoder is unchanged. The driver matches
GPZ's segment order before evaluating errors in the original units.
