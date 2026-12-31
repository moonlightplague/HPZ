# Six-field benchmark results

**HPZ FAST compressed fastest on the GPU in 11 of 12 cases and produced
the smallest archive in all 12.** Across HACC, HM1 and EXAALT, GPU
compression improved **19.39×** over the [earlier HPZ run](https://github.com/moonlightplague/HPZ/blob/444e5ada606aa60436b551319cd8e88cf4222ab4/benchmarks/six-field/SUMMARY.md).
Active compression kernels improved **2.08×**. Compared with the faster
adapter in each case, HPZ averaged **1.29×** the GPU throughput and
**1.20×** the active compression kernel throughput.

The geometric mean compression ratio (CR) fell **1.74%** from the earlier
HPZ run. It remained **1.58×** the better adapter's CR per case on average.
The smallest lead was **5.96%** on EXAALT at `1e-5`. All 36 cases preserved
position–velocity associations and met all six per-field error bounds.
HPZ's maximum errors and reported PSNR were unchanged.

## Overall rates and compression

The first four numeric columns show geometric means with equal weight for
each dataset and bound. Rates use decimal GB/s of the original six float32
fields. The last column counts cases where new HPZ beat both adapters.

| Metric | Earlier HPZ | New HPZ | XnYGZip | GPZ | HPZ wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compression ratio | 9.00 | 8.84 | 5.56 | 5.18 | 12/12 |
| GPU encode | 17.50 | 339.30 | 235.01 | 255.06 | 11/12 |
| Active kernels, encode | 142.98 | 297.74 | 218.27 | 245.98 | 10/12 |
| Active kernels, decode | 287.10 | 640.72 | 626.60 | 458.90 | 8/12 |
| Host encode | 9.40 | 11.12 | 10.83 | 10.30 | 7/12 |
| Host decode | 17.37 | 17.34 | 18.96 | 18.43 | 5/12 |

## Archive size and quality

Compression ratios include all stored metadata. PSNR is the six-field score in dB, with equal weight for each range-normalized field. Triples follow the order **HPZ / XnYGZip / GPZ**.

| Dataset | Target | Earlier HPZ CR | New HPZ CR | XnYGZip CR | GPZ CR | PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HACC | `1e-2` | 120.88 | 120.88 | 20.63 | 16.70 | 44.77 / 46.22 / 44.08 |
| HACC | `1e-3` | 15.26 | 14.71 | 9.05 | 8.46 | 64.77 / 66.10 / 64.86 |
| HACC | `1e-4` | 5.90 | 5.88 | 4.83 | 4.33 | 84.78 / 86.10 / 84.78 |
| HACC | `1e-5` | 3.68 | 3.68 | 3.23 | 3.12 | 104.85 / 106.13 / 104.86 |
| HM1 | `1e-2` | 93.60 | 84.69 | 17.18 | 13.62 | 44.77 / 46.12 / 44.61 |
| HM1 | `1e-3` | 10.62 | 10.24 | 6.75 | 6.89 | 64.77 / 66.09 / 64.76 |
| HM1 | `1e-4` | 5.14 | 5.14 | 3.99 | 4.06 | 84.78 / 86.10 / 84.78 |
| HM1 | `1e-5` | 3.35 | 3.35 | 2.60 | 2.45 | 104.87 / 106.15 / 104.87 |
| EXAALT | `1e-2` | 10.20 | 9.87 | 8.03 | 7.87 | 44.77 / 46.09 / 44.77 |
| EXAALT | `1e-3` | 4.99 | 4.99 | 4.47 | 4.17 | 64.77 / 66.09 / 64.77 |
| EXAALT | `1e-4` | 3.29 | 3.29 | 3.04 | 2.88 | 84.78 / 86.10 / 84.78 |
| EXAALT | `1e-5` | 2.45 | 2.45 | 2.31 | 2.24 | 104.86 / 106.15 / 104.88 |

The largest CR loss was on HM1 at `1e-2`, from 93.60× to 84.69× (−9.52%).
This case benefits from the earlier Token coding of Hilbert gaps. The
new default favors Golomb to avoid building and decoding token tables.
Explicit `--entropy token` retains the previous option. At `1e-4` and
`1e-5`, the largest CR loss was below 0.4%. XnYGZip retained higher
six-field PSNR at every target. The CR comparison holds the requested
error bounds fixed and allows measured PSNR to vary.

![Normalized, position and velocity PSNR versus bits per particle on linear axes](results/quality.png)

## GPU and kernel throughput

All entries use GB/s. Triples follow the order **HPZ / XnYGZip / GPZ**. Speedup compares HPZ GPU compression with the earlier six-field run at the same bound.

| Dataset | Target | GPU encode | HPZ speedup | Active kernels, encode | Active kernels, decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| HACC | `1e-2` | 614.7 / 348.4 / 326.1 | 5.6× | 432.4 / 286.3 / 272.6 | 709.1 / 652.1 / 632.2 |
| HACC | `1e-3` | 439.5 / 323.6 / 315.0 | 16.6× | 336.0 / 269.2 / 264.8 | 532.8 / 610.9 / 597.2 |
| HACC | `1e-4` | 360.2 / 226.7 / 295.0 | 33.8× | 288.3 / 198.0 / 250.3 | 715.5 / 572.0 / 550.9 |
| HACC | `1e-5` | 316.9 / 211.4 / 275.4 | 47.0× | 259.9 / 186.1 / 236.1 | 718.7 / 550.6 / 437.7 |
| HM1 | `1e-2` | 590.4 / 326.9 / 315.6 | 6.2× | 435.9 / 272.7 / 265.7 | 653.4 / 642.3 / 623.5 |
| HM1 | `1e-3` | 385.5 / 257.9 / 303.4 | 19.8× | 311.0 / 222.7 / 256.9 | 475.7 / 576.2 / 520.9 |
| HM1 | `1e-4` | 337.8 / 291.8 / 286.2 | 35.4× | 279.6 / 247.7 / 245.1 | 721.2 / 558.6 / 505.1 |
| HM1 | `1e-5` | 324.7 / 208.5 / 246.5 | 52.7× | 270.5 / 184.8 / 213.9 | 786.0 / 527.5 / 297.3 |
| EXAALT | `1e-2` | 251.3 / 252.8 / 221.1 | 16.5× | 270.3 / 286.0 / 286.2 | 425.2 / 799.2 / 577.9 |
| EXAALT | `1e-3` | 213.6 / 211.1 / 191.1 | 18.1× | 228.7 / 234.8 / 239.6 | 484.6 / 815.2 / 349.9 |
| EXAALT | `1e-4` | 249.9 / 145.1 / 187.2 | 16.1× | 278.8 / 154.5 / 228.6 | 826.1 / 673.0 / 338.0 |
| EXAALT | `1e-5` | 225.4 / 132.3 / 170.0 | 17.7× | 252.3 / 142.8 / 205.1 | 821.4 / 610.7 / 287.5 |

![GPU, host and active kernel throughput across all targets](results/throughput.png)

### What explains the speedup

At HACC `1e-3`, the complete GPU encode fell from about 254 ms to 15.34 ms.
The previous device path assembled and checksummed a host vector, then
uploaded the archive. The [joint writer](../../src/joint_archive.cuh)
reuses GPU storage, transfers small layout and header records and packs
and checksums the final archive on the device. This removes the two
full-archive transfers and host buffer growth from the GPU measurement.

The [tile kernels](../../src/joint_tiles.cuh) skip constant radix digits
and reuse velocity symbols for code selection and packing. At tighter
bounds, the Lorenzo path sorts a tile-local row number with each position
and one velocity tie bit. It preserves full quantized velocity precision.
Keeping parameters in grid-constant storage avoids per-thread copies.
The v1 decoder can recover the order from the header.

### Remaining gaps

- EXAALT at `1e-2` was the only GPU compression loss, 251.3 versus
  252.8 GB/s. The five timing samples overlapped. Active compression
  kernels trailed the faster adapter by 5.5% at `1e-2` and 4.5% at `1e-3`.
- HPZ led kernel decoding in eight cases. The largest deficit was EXAALT
  at `1e-2`, with 425.2 versus 799.2 GB/s for XnYGZip. The median
  `decode_velocity_slices` kernel took 105.4 µs, compared with 27.6 µs for
  the adapter's `velocity_decode`. HPZ reconstructs velocity segments
  and Hilbert gaps in this case. At `1e-4` and `1e-5`, the simpler
  Lorenzo decoder processes four residuals per thread and led both
  adapters on all three datasets.
- The host API allocates and downloads the completed archive. Host
  compression improved 18.3% on average, and host decompression was
  nearly unchanged. Neither host rate consistently beat both adapters.

## Host-to-host throughput

Each pair shows encode / decode GB/s, including host work and transfers.

| Dataset | Target | HPZ | XnYGZip | GPZ |
| --- | ---: | ---: | ---: | ---: |
| HACC | `1e-2` | 18.58 / 20.41 | 16.66 / 21.83 | 15.45 / 21.39 |
| HACC | `1e-3` | 12.29 / 20.43 | 11.74 / 20.62 | 11.37 / 20.15 |
| HACC | `1e-4` | 8.25 / 19.21 | 8.12 / 19.10 | 7.55 / 18.68 |
| HACC | `1e-5` | 6.07 / 17.08 | 6.12 / 17.76 | 5.97 / 17.41 |
| HM1 | `1e-2` | 18.63 / 22.11 | 15.66 / 21.48 | 14.32 / 21.14 |
| HM1 | `1e-3` | 11.19 / 21.31 | 10.04 / 20.00 | 10.25 / 19.71 |
| HM1 | `1e-4` | 7.81 / 22.00 | 7.19 / 18.52 | 7.28 / 18.38 |
| HM1 | `1e-5` | 5.90 / 18.73 | 5.19 / 16.93 | 5.00 / 16.15 |
| EXAALT | `1e-2` | 15.43 / 15.56 | 18.30 / 20.19 | 13.96 / 19.68 |
| EXAALT | `1e-3` | 13.99 / 13.74 | 13.87 / 18.50 | 14.68 / 17.83 |
| EXAALT | `1e-4` | 13.32 / 12.41 | 13.99 / 17.34 | 13.31 / 16.56 |
| EXAALT | `1e-5` | 11.33 / 10.45 | 12.82 / 16.19 | 12.37 / 15.25 |

## How the comparison works

The full snapshots contain 280,953,867 HACC, 531,441,000 HM1 and
2,869,440 EXAALT particles. Each row contains six float32 fields,
`x y z vx vy vz`. Each field's absolute error limit is its original
range multiplied by the target. All codecs may change particle order.
None stores IDs or a permutation to restore the original order.

HPZ used the six-field FAST defaults with 4,096-row tiles, 33,554,432-row
chunks and automatic entropy selection. Both adapted baselines used the
same patches and settings as before. Each exposes the row order produced
by its XYZ sort. A shared GPU coder gathers velocities in that order and
packs groups of 32 using direct values or first differences. The benchmark
charges for producing the order, gathering, scaling, encoding, packaging
and all stored bytes. Each reconstructed row is checked against the same
source particle across all six fields. The [comparison guide](README.md)
describes scaling, the GPZ rounding margin and reproduction commands.

GPU compression starts after all six ranges are known and ends with the
complete archive ready for download. It includes intermediate transfers,
CPU work and synchronization. Active kernel measurements use a separate
Nsight Systems trace of the host path, including range kernels. They count
overlapping kernels once and exclude transfers and CPU time. The two
measurements cover different work, so GPU rates can exceed kernel rates.

The December 30, 2026 run used HPZ `ca67656`, XnYGZip `80fe1ac` and GPZ
`27be4e6` on a GeForce RTX 5090 (GPU 1), CUDA 12.8, driver 595.71.05,
Nsight Systems 2026.4.1 and an AMD Threadripper PRO 7985WX. Rates use
the median of five repetitions after one warm-up. Disk I/O and verification
are excluded. Host and device archive sizes and errors agreed in all 36
cases. All baseline sizes and error measurements matched the earlier run.

See the [complete CSV](results/six-field.csv) for per-field PSNR and
error fractions and the [raw JSON](results/six-field.json) for individual
timings, ranges, maximum errors and sums of squared errors.
