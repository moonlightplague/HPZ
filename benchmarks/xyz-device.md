# GPU compression from resident XYZ input to a complete device archive

HPZ FAST was faster than XnYGZip in 11 of 12 cases. Its geometric mean
speedup over XnYGZip was **1.62×**, weighting each dataset and tolerance
equally. All 12 HPZ archives matched the reference writer byte for byte,
so the new path kept the original compression ratios and reconstruction
errors. HPZ had the smallest package in every case.

At `1e-3` on HACC, the 3,371,446,404 original bytes took **6.945 ms**
to compress into a 65,441,934-byte device archive. That yields
**485.46 GB/s** and **51.52×** compression. The previous device-input API
plus a final upload took 40.526 ms, or 83.19 GB/s. The new API was 5.84×
faster at the same endpoint. The largest remaining gap was on HM1 at
`1e-4`, where HPZ ran 15.7% slower than XnYGZip and compressed 7.71×
versus 5.32×.

![Median compression throughput with min-to-max whiskers over five runs](figures/xyz-device.png)

## Timing and verification

On December 29, 2026 we used GPU 0, a GeForce RTX 5090, with an AMD
Threadripper PRO 7985WX, CUDA 12.8 and driver 595.71.05. The run used
HPZ device writer `e692029` and the benchmark driver in `4d4ae97`,
XnYGZip `80fe1ac` and GPZ `27be4e6`. The test used the original float32 XYZ
columns in snapshot order. HACC has 280,953,867 points, EXAALT 2,869,440
and HyperMillennium HM1 531,441,000. Velocities are outside this comparison.

The start event fires after the original data is on the GPU, before any
range or scaling pass. The stop event follows synchronization of all streams
once the complete package can be downloaded. This includes internal transfers,
CPU work, kernel launch gaps, checksums and metadata. The input upload,
final download, verification and disk I/O are outside the interval.
The codec processes ran sequentially. Median event times and synchronized
wall times agreed within 0.18% across all 36 codec measurements.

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
| HACC | 1e-2 | 361.38 | 587.18 | 367.58 | 419.46 | 358.01 | 302.42 | 44.12 | GPZ |
| HACC | 1e-3 | 83.19 | 485.46 | 338.58 | 405.90 | 51.52 | 32.63 | 22.56 | GPZ |
| HACC | 1e-4 | 19.01 | 342.84 | 190.80 | 360.61 | 11.07 | 8.34 | 6.05 | GPZ |
| HACC | 1e-5 | 9.21 | 316.92 | 178.81 | 305.75 | 5.26 | 4.52 | 4.13 | GPZ |
| EXAALT | 1e-2 | 48.39 | 272.55 | 160.53 | 147.26 | 18.47 | 11.78 | 11.15 | GPZ |
| EXAALT | 1e-3 | 29.14 | 237.96 | 138.59 | 123.91 | 6.50 | 5.50 | 4.68 | GPZ |
| EXAALT | 1e-4 | 20.68 | 231.16 | 86.78 | 122.43 | 3.88 | 3.51 | 3.11 | GPZ |
| EXAALT | 1e-5 | 14.92 | 221.68 | 80.74 | 111.05 | 2.77 | 2.57 | 2.41 | GPZ |
| HM1 | 1e-2 | 185.24 | 622.46 | 543.49 | 677.98 | 255.92 | 133.99 | 27.17 | GPZ |
| HM1 | 1e-3 | 43.99 | 471.17 | 291.01 | 518.43 | 29.90 | 11.61 | 12.37 | GPZ |
| HM1 | 1e-4 | 6.90 | 352.48 | 418.29 | 467.77 | 7.71 | 5.32 | 5.57 | GPZ |
| HM1 | 1e-5 | 7.08 | 331.42 | 241.16 | 297.69 | 4.29 | 2.85 | 2.53 | GPZ |

## Reproduce

```sh
CUDA_VISIBLE_DEVICES=0 bash benchmarks/xyz/throughput.sh --device HACC EXAALT HM1
python3 -B benchmarks/xyz/plot_suite.py --device-dir build/device-throughput
```

See the [setup and timing procedure](README.md#device-input-to-complete-device-archive),
[device API example](../docs/usage.md#device-input-and-device-archive),
[CSV results](results/xyz-device.csv) and [raw samples and errors](results/xyz-device.json).
