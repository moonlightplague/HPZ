# HACC XYZ compression with XnYGZip, GPZ and HPZ

The [three-dataset XYZ benchmark](xyz-suite.md) compares HPZ FAST, XnYGZip and
GPZ on HACC, HyperMillennium HM1 and EXAALT.

## FAST XYZ follow-up, December 20, 2026

**With 1,024-point tiles, HPZ FAST beat XnYGZip's compression ratio at every target and ran faster on the GPU at three of four targets.** At `1e-3` it reached 93% of XnYGZip's kernel throughput while achieving 51.52× compression versus 32.63×. FAST also finished sooner from host memory to host memory at all four targets.

These are new measurements on the same RTX 5090 and full 280,953,867-point snapshot. Rates are medians of five runs after warm-up, in decimal GB/s. The GPU columns use the union of active CUDA kernel intervals. Both host-to-host columns include CPU work and transfers. [Raw samples and errors](results/hacc-xyz-fast.json) include the HIGH rerun.

| Target | XnYGZip CR | FAST CR | XnYGZip GPU | FAST GPU | XnYGZip host-to-host | FAST host-to-host |
|---:|---:|---:|---:|---:|---:|---:|
| 1e-2 | 302.42× | 358.01× | 946.4 | 969.9 | 17.22 | 21.95 |
| 1e-3 | 32.63× | 51.52× | 771.7 | 720.3 | 13.31 | 19.54 |
| 1e-4 | 8.34× | 11.07× | 278.4 | 455.9 | 8.60 | 14.24 |
| 1e-5 | 4.52× | 5.26× | 253.0 | 424.0 | 6.22 | 9.36 |

All three configurations passed every coordinate bound. FAST and HIGH had identical maximum errors and matched in PSNR to two decimal places. XnYGZip retained its PSNR advantage. For the smallest files, use HIGH. At `1e-3` it achieved 104.63× CR by grouping particles across the whole chunk. FAST groups only within tiles, which gives up some of that compression.

### How much came from faster kernels?

The new FAST encoder ranks Morton keys in shared memory and uses native warp reductions to choose Golomb codes. For host inputs, FAST also scans the ranges on up to 16 CPU threads, cutting uploads from 6.74 GB to 3.37 GB. XnYGZip already computes its bound on the CPU. With input already on the device, the new CUDA kernels were **1.48–1.80× faster** than the previous FAST kernels, including the GPU range scan in both versions.

| Target | Host input, previous GPU GB/s | Host input, new GPU GB/s | Device input, previous GPU GB/s | Device input, new GPU GB/s |
|---:|---:|---:|---:|---:|
| 1e-2 | 415.2 | 969.9 | 419.5 | 621.8 |
| 1e-3 | 335.2 | 720.3 | 336.3 | 504.0 |
| 1e-4 | 199.4 | 455.9 | 199.7 | 359.4 |
| 1e-5 | 190.1 | 424.0 | 190.0 | 337.7 |

At each target, the complete FAST files matched byte for byte across input locations and revisions (`8d340ad` and `4a03ab5`). The [additional timing samples and file hashes](results/hacc-xyz-fast-checks.json) use the same tile, chunk and stream settings. For the device check, all three arrays were uploaded once before warm-up and passed through `Fields::on_device = true`. Each measured call still produced the compressed file in host memory.

### Running the comparison

Use `--pos-only --tile 1024 --entropy golomb -m rel -e 1e-3` for FAST or
`--pos-only --high --entropy token -m rel -e 1e-3` for HIGH with the HPZ CLI.
The following benchmark commands rerun the host-input comparison with XnYGZip,
HPZ HIGH with token selection and HPZ FAST with Golomb coding. Both HPZ
configurations use 33,554,432-point chunks, three streams and libdeflate CRC32.
See the [build requirements](#reproduction).

```sh
bash benchmarks/xyz/build.sh
CUDA_VISIBLE_DEVICES=0 bash benchmarks/xyz/run.sh data/EXASKY-HACC-data-medium-size --fast
```

## Original HIGH comparison, December 17, 2026

**HPZ produced the smallest files at all four targets. XnYGZip achieved the highest PSNR. GPZ ran the fastest GPU kernels.** When CPU work and transfers counted, HPZ led at the two tightest targets. XnYGZip led at `1e-2`. At `1e-3`, GPZ and XnYGZip were close enough that their five-run ranges overlapped.

The benchmark used all **280,953,867 points** from SDRBench `EXASKY-HACC-data-medium-size`. The three float32 position arrays occupy 3,371,446,404 bytes, or 96 bits per point. Each target limits the error in each coordinate to that fraction of its original range.

**Only XnYGZip and HPZ met every coordinate target.** GPZ slightly exceeded the requested bound on each axis at every setting. For example, at `1e-5` the largest Y error was 0.00256348 against a limit of 0.00256000. The GPZ results below include those exceedances.

## Bitrate versus PSNR

![XYZ PSNR versus bits per point for all four targets and a detail view of the two tightest targets](figures/hacc-xyz-quality.png)

At `1e-4`, HPZ and GPZ delivered nearly identical PSNR, **84.78 and 84.77 dB**. HPZ used 6.94 bits per point versus GPZ's 15.87, a 56% reduction. XnYGZip used 11.51 bits per point and reached 88.00 dB. Its Euclidean radius imposes a stricter constraint near the corners of the allowed coordinate box. Equal targets therefore give different average errors.

Each marker represents one measured setting. The left panel uses a logarithmic bitrate axis to show the full range. The right panel shows the two tightest targets on a linear axis. Lines connect samples for each codec.

## GPU compression throughput

![GPZ leads GPU kernel throughput at all four relative error targets](figures/hacc-xyz-gpu.png)

GPZ achieved **630–1,472 GB/s** in active CUDA kernels. At `1e-4` its kernels occupied 3.65 ms, compared with 12.11 ms for XnYGZip and 37.20 ms for HPZ. This metric excludes CPU processing, copies and gaps between kernels. It measures only the GPU work each implementation assigns to kernels.

## Total compression throughput without file I/O

![Host-to-host compression throughput including CPU processing and transfers. HPZ leads at 1e-4 and 1e-5.](figures/hacc-xyz-total.png)

At `1e-4`, HPZ completed compression in **340 ms** (9.91 GB/s), ahead of XnYGZip at 384 ms (8.77 GB/s) and GPZ at 423 ms (7.97 GB/s). At `1e-5`, HPZ reached 7.42 GB/s, 16% above GPZ and 17% above XnYGZip.

The transfer measurements help explain the change in ranking. HPZ uploads about 6.74 GB for the range and encoding passes. The other two codecs upload about 3.37 GB after host preprocessing. HPZ returns fewer bytes to the CPU, particularly as the target tightens. At `1e-4` the measured downloads were 251 MB for HPZ, 405 MB for XnYGZip and 557 MB for GPZ. Allocation, synchronization and concurrent transfers also affect wall time. Subtracting kernel time from wall time would overstate CPU work.

## Positions only

| Relative target | Codec | Compressed bytes | Total CR (×) | Bitrate (bits/point) | PSNR (dB) | GPU encode (GB/s) | Total encode (GB/s) | Fields over target |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1e-2 | XnYGZip | 11,148,360 | 302.42 | 0.3174 | 49.12 | 944.1 | 17.11 | None |
| 1e-2 | GPZ | 76,414,930 | 44.12 | 2.1759 | 42.78 | 1472.3 | 16.36 | x, y, z |
| 1e-2 | HPZ | 243,096 | 13,868.79 | 0.0069 | 44.76 | 306.0 | 12.20 | None |
| 1e-3 | XnYGZip | 103,338,239 | 32.63 | 2.9425 | 68.03 | 772.3 | 13.06 | None |
| 1e-3 | GPZ | 149,473,798 | 22.56 | 4.2562 | 64.99 | 1297.9 | 13.23 | x, y, z |
| 1e-3 | HPZ | 32,223,736 | 104.63 | 0.9176 | 64.77 | 218.6 | 11.80 | None |
| 1e-4 | XnYGZip | 404,184,480 | 8.34 | 11.5089 | 88.00 | 278.4 | 8.77 | None |
| 1e-4 | GPZ | 557,195,506 | 6.05 | 15.8658 | 84.77 | 923.9 | 7.97 | x, y, z |
| 1e-4 | HPZ | 243,813,912 | 13.83 | 6.9425 | 84.78 | 90.6 | 9.91 | None |
| 1e-5 | XnYGZip | 745,384,824 | 4.52 | 21.2244 | 108.00 | 253.3 | 6.33 | None |
| 1e-5 | GPZ | 815,359,926 | 4.13 | 23.2169 | 104.76 | 630.3 | 6.39 | x, y, z |
| 1e-5 | HPZ | 575,994,684 | 5.85 | 16.4011 | 104.88 | 77.3 | 7.42 | None |

## Reading the measurements

- **Storage.** For a complete encoded size of `B` bytes and `N` points, bitrate is `8B/N` and total CR is `12N/B`. Counts include headers, size tables and the scale manifests needed for decoding. No order permutation is stored.
- **Quality.** PSNR is `10 log10(N × (range_x² + range_y² + range_z²) / (SSE_x + SSE_y + SSE_z))`. Each SSE sums squared errors on the matching original and decoded coordinates in original units. This uses the bounding-box diagonal and the root mean squared pointwise Euclidean distance. The maximum-error checks compare each axis against its own unrounded bound with no extra tolerance.
- **GPU throughput.** Nsight Systems recorded a separate series of five encodes per setting after a warm-up. The denominator is the median duration of the union of CUDA kernel intervals per encode. This counts overlapping kernels once across streams and excludes the benchmark markers. HPZ computes ranges on the GPU. The other two codecs receive absolute bounds from the CPU adapter.
- **Total throughput.** Five unprofiled wall-clock measurements followed a warm-up for each setting. Timing starts with the original XYZ fields in pageable host RAM and ends with synchronized compressed bytes and decoder metadata in host RAM. It includes range calculation, required scaling, CPU processing, codec allocations, host/device transfers and output preparation. Inputs and reusable scaling arrays were allocated before timing. The dataset shape and range ratios were checked once before benchmarking. File reads and writes, decoding and verification are excluded.
- **Graphs.** Both throughput metrics divide the original XYZ byte count by median time in decimal GB/s. Whiskers cover the minimum and maximum rates across the five samples. The original [HACC comparison](hacc-codec-comparison.md) uses file-to-file timings and a different CPU codec, XnYZip.

## Codec settings and verification

- **XnYGZip** (`80fe1ac`) used default search, 1,024-point blocks and one full-snapshot sampling batch. The 56-byte header, packed 16-bit size table and payload are separate host buffers. A 74-byte manifest records the inverse scaling. The upstream verifier checked decoded lattice multisets, exceptions and lossless blocks. A build-local copy of its verification function also accumulated per-axis errors.
- **GPZ** (`27be4e6`) used float32, no nvCOMP, absolute bounds rounded down and segment sizes 2, 2, 32 and 64 in table order. Storage includes a 70-byte inverse scaling manifest. Verification reproduced the stable segment sort and lane order of each 1,024-point tile, including the partial final tile.
- **HPZ** (`c65f760`) used positions only, HIGH mode, relative bounds, token entropy selection, 33,554,432-point chunks, three streams and libdeflate CRC32. Its order-aware verified decode supplied per-axis errors.
- **Common tolerance mapping.** The XYZ ranges are approximately 64, 256 and 256. For the two single-tolerance codecs the adapter divides Y and Z by four exactly in float32, scans X and uses the relative target times its range. GPZ uses that value as an axis bound. XnYGZip uses the nearest float32 as a Euclidean radius in scaled space. The adapter uses 16 OpenMP threads. Error measurements undo the scaling. HPZ uses the original fields.

## Reproduction

The December 17, 2026 runs used GPU 0 on a GeForce RTX 5090, a Threadripper PRO 7985WX, CUDA 12.8, GCC 13.3 and Nsight Systems 2026.4.1. The codecs ran sequentially. GPU utilization sampled immediately before each run was 0%. Results describe this machine, host-memory layout and configuration.

[Raw samples and error statistics](results/hacc-xyz.json) include every wall and kernel time, median transfer byte counts and per-axis errors. The scripts expect the GPZ and XnYGZip checkouts at the revisions above in sibling directories. Set `GPZ_DIR` and `XNYGZIP_DIR` to change their paths. The build uses CUDA architecture 120 and the toolkit's bundled CUB. Run from the HPZ root with Python 3 and Matplotlib available.

```sh
bash benchmarks/xyz/build.sh
CUDA_VISIBLE_DEVICES=0 bash benchmarks/xyz/run.sh data/EXASKY-HACC-data-medium-size
python3 benchmarks/xyz/plot.py
```

The runner prints the table rows and writes the JSON. The plotting script can also regenerate the figures directly from the checked-in JSON without a GPU or dataset.
