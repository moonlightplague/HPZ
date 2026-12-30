# Six-field benchmark results

**HPZ FAST produced the smallest archive in all 12 dataset and target
pairs.** Across those pairs, its compression ratio was 1.62× that of
adapted XnYGZip and 1.74× that of adapted GPZ, using equal-weight geometric
means. All 36 cases preserved position–velocity associations and met
the requested bounds on all six fields.

**Both adapted baselines compressed faster on the GPU in every pair.**
For host-to-host compression and decompression, HPZ led in seven pairs
each, including all four targets on HM1. The four EXAALT cases and HACC
at `1e-5` favored the baselines. Small timing differences on this shared
machine should be interpreted cautiously.

## How the comparison works

The inputs are the full HACC (280,953,867 particles), HM1 (531,441,000)
and EXAALT (2,869,440) snapshots. Each particle contains six float32
values, `x y z vx vy vz`. Each field has its own absolute limit equal to
the relative target times its original range. Particle IDs and restoration
of original row order are excluded for all three codecs.

HPZ uses its native six-field FAST defaults. The other two codecs handle
XYZ, so the benchmark patches their encoders in the build directory.
Each records the source row during its own sort. A shared GPU coder
gathers velocities in that exact order, quantizes each component and
packs groups of 32 values using either direct values or first differences.
The decoder needs no row map. The benchmark charges for generating the
map, gathering, scaling, coding and packaging, and counts all stored bytes.

Verification checks a one-to-one match to source particles and compares
all six reconstructed values with the same source row. The adapters
scale Y and Z for their single position tolerance. GPZ reserves
`1.5e-7` of each position range for float32 rounding. This addresses
the small overruns in the [XYZ study](../position-only/SUMMARY.md).
The checks use the original requested limits. See the [implementation
and timing guide](README.md) for the patches, settings and reproduction
commands. XnYGZip and GPZ below refer to these extensions.

## Compression ratio across all targets

| Dataset | Relative target | HPZ FAST | XnYGZip + velocity | GPZ + velocity |
| --- | ---: | ---: | ---: | ---: |
| HACC | 1e-2 | 120.88× | 20.63× | 16.70× |
| HACC | 1e-3 | 15.26× | 9.05× | 8.46× |
| HACC | 1e-4 | 5.90× | 4.83× | 4.33× |
| HACC | 1e-5 | 3.68× | 3.23× | 3.12× |
| HM1 | 1e-2 | 93.60× | 17.18× | 13.62× |
| HM1 | 1e-3 | 10.62× | 6.75× | 6.89× |
| HM1 | 1e-4 | 5.14× | 3.99× | 4.06× |
| HM1 | 1e-5 | 3.35× | 2.60× | 2.45× |
| EXAALT | 1e-2 | 10.20× | 8.03× | 7.87× |
| EXAALT | 1e-3 | 4.99× | 4.47× | 4.17× |
| EXAALT | 1e-4 | 3.29× | 3.04× | 2.88× |
| EXAALT | 1e-5 | 2.45× | 2.31× | 2.24× |

The largest difference was on HACC at `1e-2`. HPZ used 55.8 MB,
XnYGZip 326.9 MB and GPZ 403.8 MB. The gap narrowed at tighter targets.
XnYGZip delivered 3.12–4.36 dB higher position PSNR and 1.28–1.46 dB
higher normalized six-field PSNR than HPZ at the same targets. Velocity
PSNR agreed across all codecs to two decimal places.

![Normalized, position and velocity PSNR versus bits per particle on linear axes](results/quality.png)

## Quality and throughput at `1e-3`

PSNR weights each range-normalized field equally. Rates are decimal GB/s
of original data. Paired rates show compression / decompression.

| Dataset | Codec | Bits/particle | PSNR (dB) | Host | GPU compression | Active kernels |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HACC | HPZ FAST | 12.59 | 64.77 | 12.75 / 20.65 | 26.53 | 191.79 / 218.52 |
| HACC | XnYGZip | 21.22 | 66.10 | 11.75 / 20.56 | 323.76 | 269.25 / 611.18 |
| HACC | GPZ | 22.70 | 64.86 | 11.09 / 20.32 | 314.94 | 264.68 / 596.87 |
| HM1 | HPZ FAST | 18.07 | 64.77 | 11.27 / 21.95 | 19.51 | 181.67 / 236.07 |
| HM1 | XnYGZip | 28.42 | 66.09 | 10.06 / 19.89 | 257.95 | 222.68 / 576.19 |
| HM1 | GPZ | 27.88 | 64.76 | 10.21 / 19.83 | 303.48 | 256.87 / 520.72 |
| EXAALT | HPZ FAST | 38.50 | 64.77 | 7.44 / 13.49 | 11.82 | 166.23 / 395.09 |
| EXAALT | XnYGZip | 42.95 | 66.09 | 14.12 / 18.42 | 209.22 | 233.44 / 813.32 |
| EXAALT | GPZ | 46.01 | 64.77 | 13.24 / 17.80 | 193.76 | 237.82 / 349.82 |

GPU compression starts after range measurement and ends when the complete
archive is ready for download. HPZ stages six-field archives through host
memory and copies them back to the GPU. The adapters leave both archive
parts on the device. This distinction matters on HM1, where HPZ took
654 ms for GPU compression and XnYGZip took 49 ms. With host input and
host output, HPZ took 1,131 ms and XnYGZip took 1,268 ms.

Active kernel rates come from separate traces of the host path. They
exclude transfers and CPU work and count overlapping kernels once.
XnYGZip and GPZ each led GPU compression in six pairs. XnYGZip had the
highest active kernel decompression rate in all 12.

![GPU, host and active kernel throughput at each relative target](results/throughput.png)

The December 30, 2026 run used HPZ `5968683`, XnYGZip `80fe1ac` and GPZ
`27be4e6` on a GeForce RTX 5090 (GPU 1) with CUDA 12.8, driver 595.71.05,
Nsight Systems 2026.4.1 and an AMD Threadripper PRO 7985WX. Each rate
uses the median of five repetitions after one warm-up. Disk I/O and
verification are excluded. The [full CSV](results/six-field.csv) includes
per-field PSNR and error fractions. The [raw JSON](results/six-field.json)
contains the timings, ranges, maximum errors and sums of squared errors.
