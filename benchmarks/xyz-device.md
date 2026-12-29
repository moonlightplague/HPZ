# GPU compression after the XYZ range scan

HPZ FAST was faster than XnYGZip in 11 of 12 cases. Its geometric mean
speedup over XnYGZip was **1.79×**, weighting each dataset and tolerance
equally. All 12 HPZ archives matched the reference writer byte for byte.
HPZ had the smallest package in every case.

At `1e-3` on HACC, the 3,371,446,404 original bytes took **4.5895 ms**
to compress into a 65,441,934-byte device archive after the range scan.
That yields **734.60 GB/s** and **51.52×** compression. The baseline API
plus a final upload took 43.598 ms, or 77.33 GB/s. The new API was 9.50×
faster at the same endpoint. The largest remaining gap was on HM1 at
`1e-4`, where HPZ ran 19.7% slower than XnYGZip and compressed 7.71×
versus 5.32×.

![Median compression throughput with min-to-max whiskers over five runs](figures/xyz-device.png)

## Timing and verification

On December 29, 2026 we used GPU 1, a GeForce RTX 5090, with an AMD
Threadripper PRO 7985WX, CUDA 12.8 and driver 595.71.05. The run used
HPZ device writer `e692029` and the benchmark driver in `c2a7e53`,
XnYGZip `80fe1ac` and GPZ `27be4e6`. The test used the original float32 XYZ
columns in snapshot order. HACC has 280,953,867 points, EXAALT 2,869,440
and HyperMillennium HM1 531,441,000. Velocities are outside this comparison.

The start event follows the full XYZ min/max reduction, transfer and
validation. The stop event follows synchronization of all streams once
the complete package can be downloaded. The interval includes bound
calculation, scaling, intermediate transfers, CPU work, launch gaps,
checksums and metadata. GPZ's internal sampling for segment selection
remains part of its encoder. Initial upload, range search, final download,
verification and disk I/O are excluded.

The codec processes ran sequentially. Median event times and synchronized
wall times differed by at most 0.36% across the 36 codec measurements.
A separate Nsight Systems trace on EXAALT confirmed that all 96 start
events followed the range scan and preceded scaling or encoding, including
warm-ups and both HPZ paths. The [earlier report](https://github.com/moonlightplague/HPZ/blob/c335e183e5c1540cf3b503aa47294a0c116a153e/benchmarks/xyz-device.md)
includes the scan and uses GPU 0. The different timing boundaries and GPU
slots limit direct comparisons of the two runs.

The rates below use one warm-up and five timed calls. The baseline uses
the same 1,024-point FAST tiles and Golomb coding via the host-returning
API with device input and a timed re-upload. The optimized API reuses
its device workspace. XnYGZip and GPZ use a single bound, so the timed
GPU adapter rescales two axes on HACC and EXAALT. HM1 requires no scaling.
Both packages include a 24-byte inverse scaling prefix. The GPZ decoder
uses the [build-local correction](xyz/gpz-decoder.patch). Its timed encoder
is unchanged.

HPZ and XnYGZip met the requested maximum absolute error on every axis.
GPZ exceeded the bound on all three axes at every target, by up to 0.523%
of the requested tolerance. Its rates describe the measured output and do
not establish equivalent accuracy.

## Compression throughput in GB/s and compression ratio in ×

| Dataset | Target | Baseline HPZ | HPZ FAST | XnYGZip | GPZ | HPZ CR | XnYGZip CR | GPZ CR | Over bound |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| HACC | 1e-2 | 417.02 | 998.67 | 493.31 | 594.74 | 358.01 | 302.42 | 44.12 | GPZ |
| HACC | 1e-3 | 77.33 | 734.60 | 443.56 | 567.23 | 51.52 | 32.63 | 22.56 | GPZ |
| HACC | 1e-4 | 18.52 | 449.11 | 218.60 | 483.42 | 11.07 | 8.34 | 6.05 | GPZ |
| HACC | 1e-5 | 8.93 | 406.38 | 202.53 | 390.25 | 5.26 | 4.52 | 4.13 | GPZ |
| EXAALT | 1e-2 | 52.15 | 307.18 | 176.78 | 166.31 | 18.47 | 11.78 | 11.15 | GPZ |
| EXAALT | 1e-3 | 30.15 | 290.98 | 154.05 | 135.13 | 6.50 | 5.50 | 4.68 | GPZ |
| EXAALT | 1e-4 | 20.15 | 266.41 | 92.04 | 133.72 | 3.88 | 3.51 | 3.11 | GPZ |
| EXAALT | 1e-5 | 14.68 | 245.78 | 84.28 | 118.94 | 2.77 | 2.57 | 2.41 | GPZ |
| HM1 | 1e-2 | 154.81 | 988.53 | 797.98 | 1142.22 | 255.92 | 133.99 | 27.17 | GPZ |
| HM1 | 1e-3 | 49.12 | 652.50 | 348.39 | 748.85 | 29.90 | 11.61 | 12.37 | GPZ |
| HM1 | 1e-4 | 8.14 | 442.50 | 550.89 | 651.84 | 7.71 | 5.32 | 5.57 | GPZ |
| HM1 | 1e-5 | 8.49 | 413.71 | 278.27 | 362.12 | 4.29 | 2.85 | 2.53 | GPZ |

## Reproduce

```sh
CUDA_VISIBLE_DEVICES=1 bash benchmarks/xyz/throughput.sh --device HACC EXAALT HM1
python3 -B benchmarks/xyz/plot_suite.py --device-dir build/device-throughput
```

See the [setup and timing procedure](README.md#device-input-to-complete-device-archive),
[device API example](../docs/usage.md#device-input-and-device-archive),
[CSV results](results/xyz-device.csv) and [raw samples and errors](results/xyz-device.json).
