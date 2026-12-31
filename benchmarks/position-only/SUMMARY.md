# XYZ benchmark results

**HPZ FAST produced the smallest archive in all 12 comparisons.** XnYGZip
delivered 3.12–4.36 dB higher PSNR at the same requested error bounds.
Both codecs met every bound. GPZ exceeded the bound on all three axes in
each comparison, by up to 0.523% of the requested tolerance.

The December 30, 2026 run compared three codecs on the full HACC, HM1 and
EXAALT snapshots. Each of the 36 measurements covers float32 XYZ positions
at a relative error target of `1e-2`, `1e-3`, `1e-4` or `1e-5` per axis.

## Across all four targets

The table compares the two codecs that met every bound. Each ratio is the
geometric mean of HPZ FAST divided by XnYGZip, with equal weight for each
dataset and target. Values above 1 favor HPZ FAST.

| Metric | HPZ FAST / XnYGZip | Cases where HPZ FAST led |
| --- | ---: | ---: |
| Compression ratio | 1.42× | 12 of 12 |
| Host-to-host compression | 1.44× | 12 of 12 |
| Host-to-host decompression | 1.10× | 10 of 12 |
| GPU compression | 1.78× | 11 of 12 |
| Active kernel compression | 1.44× | 9 of 12 |
| Active kernel decompression | 0.65× | 0 of 12 |

XnYGZip had faster decompression kernels in every case. Once transfers
and CPU work were included, HPZ FAST had higher decompression throughput
in 10 cases. XnYGZip retained the lead on EXAALT at `1e-4` and `1e-5`.

HM1 at `1e-4` was the only case where XnYGZip compressed faster on the GPU
than HPZ FAST (549.04 vs. 440.81 GB/s). Their host compression rates were
within 0.24% of each other. The machine was shared during parts of HACC
and HM1, so small differences may reflect other workloads.

## Results at a relative error target of `1e-3`

At this target, each axis allows a maximum absolute error of 0.1% of its
range. On HM1, HPZ FAST used **61.2% fewer bytes** than XnYGZip
(213.3 MB vs. 549.1 MB), while XnYGZip achieved 3.23 dB higher PSNR.

All rates are in decimal GB/s. Paired rates show compression / decompression.
CR is original size divided by archive size.

| Dataset | Codec | CR | Bits/point | PSNR (dB) | Host | GPU compression | Active kernels |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HACC | HPZ FAST | 51.52× | 1.86 | 64.77 | 21.37 / 20.54 | 731.72 | 673.49 / 720.52 |
| HACC | XnYGZip | 32.63× | 2.94 | 68.03 | 13.41 / 16.58 | 442.33 | 759.99 / 1360.34 |
| HACC | GPZ† | 22.56× | 4.26 | 64.99 | 12.55 / 16.01 | 569.69 | 1288.87 / 1225.05 |
| HM1 | HPZ FAST | 29.90× | 3.21 | 64.77 | 19.52 / 22.71 | 649.28 | 618.80 / 667.09 |
| HM1 | XnYGZip | 11.61× | 8.27 | 68.00 | 11.20 / 20.25 | 347.08 | 348.13 / 1074.56 |
| HM1 | GPZ† | 12.37× | 7.76 | 64.74 | 10.37 / 17.29 | 740.00 | 776.99 / 767.58 |
| EXAALT | HPZ FAST | 6.50× | 14.76 | 64.78 | 12.80 / 13.69 | 295.86 | 444.83 / 862.92 |
| EXAALT | XnYGZip | 5.50× | 17.45 | 68.00 | 8.86 / 13.01 | 152.85 | 297.66 / 1381.31 |
| EXAALT | GPZ† | 4.68× | 20.51 | 64.76 | 9.28 / 13.22 | 133.19 | 315.93 / 258.11 |

† GPZ missed the requested error bounds. Open markers flag these measurements
in the plots.

![PSNR versus bits per XYZ point on linear axes](results/quality.png)

![Throughput across all four targets for each dataset](results/throughput.png)

## How to read the timings

The run used HPZ `3d4afa6` on a GeForce RTX 5090 with CUDA 12.8. Each rate
uses the original XYZ byte count and the median of five timed runs after
one warm-up. Disk I/O and verification are excluded.

- **Host** includes CPU work, transfers and scaling, with input and output in host memory.
- **GPU compression** starts after the range scan and ends with a complete archive ready for download. It includes CPU work and intermediate transfers.
- **Active kernel throughput** counts time when at least one CUDA kernel runs on the host-to-host path. Overlapping kernels count once.

See the [full table](results/xyz.csv), [raw samples](results/xyz.json)
and [measurement and reproduction guide](README.md).
