# HACC medium compression ratios and throughput

The input was the full SDRBench `EXASKY-HACC-data-medium-size` snapshot with 280,953,867 particles. Positions occupy 3,371,446,404 bytes. Adding the three velocities brings the total to 6,742,892,808 bytes. All six fields are little-endian float32. For each field, the maximum allowed absolute error equals the relative target times that field's original range.

**The GPUs were busy.** On December 4, 2026, other jobs shared both GeForce RTX 5090 GPUs, with utilization sampled at 99–100%. For the I/O measurements, HPZ ran on GPU 0. GPZ and cuSZp2 ran on GPU 1. The host used an AMD Ryzen Threadripper PRO 7985WX and the CUDA 12.8 toolkit. Independent codec runs also overlapped on the host. Each I/O rate represents one encode or decode under that load.

## Positions only

| Relative target | Codec | Compressed bytes | Total CR (×) | I/O encode (GB/s) | I/O decode (GB/s) | Device encode (GB/s) | Device decode (GB/s) | Fields over target |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1e-2 | XnYZip | 210,579 | 16,010.36 | 0.233 | 0.789 | — | — | x, y, z |
| 1e-2 | LCP | 486,894 | 6,924.40 | 0.109 | 0.557 | — | — | None |
| 1e-2 | HPZ | 243,096 | 13,868.79 | 2.722 | 1.035 | 298.9 | 168.1 | None |
| 1e-2 | GPZ | 76,414,930 | 44.12 | 0.390 | 0.499 | 1277.2 | 1148.4 | x, y, z |
| 1e-3 | XnYZip | 30,402,021 | 110.90 | 0.122 | 0.424 | — | — | x, y, z |
| 1e-3 | LCP | 30,758,004 | 109.61 | 0.092 | 0.539 | — | — | None |
| 1e-3 | HPZ | 32,223,736 | 104.63 | 2.511 | 1.043 | 161.1 | 270.1 | None |
| 1e-3 | GPZ | 149,473,798 | 22.56 | 0.396 | 0.497 | 876.5 | 1092.9 | x, y, z |
| 1e-4 | XnYZip | 237,864,941 | 14.17 | 0.032 | 0.146 | — | — | x, y, z |
| 1e-4 | LCP | 241,706,759 | 13.95 | 0.099 | 0.395 | — | — | None |
| 1e-4 | HPZ | 243,813,912 | 13.83 | 1.933 | 1.008 | 66.5 | 370.3 | None |
| 1e-4 | GPZ | 557,195,506 | 6.05 | 0.393 | 0.482 | 822.8 | 890.2 | x, y, z |
| 1e-5 | XnYZip | 628,906,691 | 5.36 | 0.019 | 0.106 | — | — | x, y, z |
| 1e-5 | LCP | 595,696,857 | 5.66 | 0.058 | 0.230 | — | — | None |
| 1e-5 | HPZ | 575,994,684 | 5.85 | 1.318 | 0.978 | 59.6 | 647.4 | None |
| 1e-5 | GPZ | 815,359,926 | 4.13 | 0.397 | 0.472 | 493.6 | 393.6 | x, y, z |

At `1e-5`, HPZ achieved 5.85× and chunked LCP achieved 5.66× with every coordinate within the target. For the same setting, the absolute target on `y` was about 0.002560. XnYZip reached 0.002579 and GPZ reached 0.002563.

## Positions and velocities

| Relative target | Codec | Compressed bytes | Total CR (×) | I/O encode (GB/s) | I/O decode (GB/s) | Device encode (GB/s) | Device decode (GB/s) | Fields over target |
|---:|:---|---:|---:|---:|---:|---:|---:|:---|
| 1e-2 | APZ | 37,046,445 | 182.01 | 0.061 | 0.414 | — | — | vx, vz |
| 1e-2 | HPZ | 29,352,410 | 229.72 | 2.981 | 1.086 | 158.2 | 242.5 | None |
| 1e-2 | GPZ + cuSZp2 | 421,586,585 | 15.99 | 0.195 | 0.685 | 504.3 | 1083.0 | x, y, z, vy, vz |
| 1e-3 | APZ | 434,311,512 | 15.53 | 0.052 | 0.246 | — | — | None |
| 1e-3 | HPZ | 391,767,127 | 17.21 | 2.425 | 0.983 | 113.2 | 145.9 | None |
| 1e-3 | GPZ + cuSZp2 | 761,438,959 | 8.86 | 0.201 | 0.667 | 412.8 | 987.1 | x, y, z, vx, vy, vz |
| 1e-4 | APZ | 1,126,889,682 | 5.98 | 0.045 | 0.153 | — | — | None |
| 1e-4 | HPZ | 1,105,935,226 | 6.10 | 1.702 | 1.056 | 61.2 | 240.9 | None |
| 1e-4 | GPZ + cuSZp2 | 1,519,823,580 | 4.44 | 0.203 | 0.648 | 444.7 | 844.1 | x, y, z, vx, vy, vz |
| 1e-5 | APZ | 1,880,671,655 | 3.59 | 0.037 | 0.116 | — | — | None |
| 1e-5 | HPZ | 1,797,929,162 | 3.75 | 1.201 | 1.032 | 57.5 | 237.1 | None |
| 1e-5 | GPZ + cuSZp2 | 2,113,753,629 | 3.19 | 0.188 | 0.613 | 352.1 | 512.9 | x, y, z, vx, vy, vz |

At `1e-3`, HPZ and APZ both met the target on all six fields, at 17.21× and 15.53× respectively. GPZ + cuSZp2 reached 8.86× with some values over target in each field.

## Reading the measurements

- **Total CR** divides the original field bytes by the complete compressed size. Sizes include codec headers, decoder manifests where required, and APZ's correction streams. All codecs can return particles in a different row order. Verification accounts for that order. The six-field comparisons retain the association between each particle's position and velocity.
- **I/O encode and decode throughput** divide the same original byte count by elapsed seconds, in decimal GB/s. The measurements cover file reads and writes, data layout changes, and host/device transfers for GPU codecs. The runs used the normal OS file cache and local NVMe scratch space. Each direction was timed separately. Verification runs outside those times. For codecs that take absolute tolerances, encoding includes the measured field-range scan and input preparation, each measured once and charged to every applicable row.
- **Device encode and decode throughput** use the same original byte count and codec settings. Nsight Systems 2026.4.1 measured GPU kernel activity on the full snapshot, with each codec profiled separately on GPU 0. The rates use the median of three timings per direction. Kernel time comes from the union of the CUDA kernel intervals in each trace. That counts overlapping kernels once and excludes gaps between kernels, host work, memory transfers, and file I/O. For GPZ + cuSZp2, each sample sums GPZ and the three velocity kernel timings. The rate divides the six-field byte count by the median total. GPU 0 was shared during profiling. A dash marks CPU-only codecs.
- **Fields over target** lists every field with at least one decoded value outside its requested bound, using the original units and no floating-point tolerance. “None” means every value passed. A row with an exceedance reports the size and speed actually achieved at the requested setting.

## Codec settings

- **XnYZip** (`dad0dae`), **LCP** (`576dcec`), and **GPZ** (`27be4e6`) take one position tolerance. The ranges of `y` and `z` are exactly four times the range of `x` on this snapshot. Multiplying those axes by ¼ before encoding and by 4 after decoding gives all three the same range. XnYZip used interleaved coordinates, cube quantization, Z order, RLE, and a radius of √3 times the scaled coordinate bound. LCP used separate axis files and the scaled absolute bound. XnYZip and LCP encode times include writing their verification permutations. Decoding needs only the compressed payload and the small decoder manifest.
- **LCP at `1e-5`** used consecutive chunks of up to 33,554,432 particles after the full-snapshot stream failed to decode. The entry includes all nine compressed streams and their manifest, writing the chunk inputs, and assembling the decoded axes. The other LCP rows used a single stream.
- **HPZ** (`955db3d`) used HIGH mode with `-m rel --entropy token`, the default 33,554,432-particle chunks and the default stream count. The position comparison added `--pos-only`. Compression and decompression used separate CLI invocations. A separate verified decode checked each field.
- **GPZ** used float32 absolute bounds rounded down, CUDA architecture 120, and no nvCOMP. Segment sizes were 2, 2, 32, and 64 for successively tighter targets. The benchmark build omitted the CLI's five warm-up iterations in each direction for single-pass file timing.
- **GPZ + cuSZp2** reused the measured GPZ position stream and times from the first table. The encoder reproduced GPZ's stable segment sort within each 1,024-particle tile and gathered all three velocity fields into the decoded position order. It compressed each velocity independently with cuSZp V2.0.1 (`240240b`) in float32 outlier mode, rounding its absolute bound down. Gathering and writing the reordered velocities took 21.6–24.1 seconds per run. Encoding includes that time and three serial velocity encodes. Decode time sums the position decode and three velocity decodes. Storage includes the four streams and one manifest.
- **APZ** (`dd8f02d`) used `roundtrip --pos-compressor xnyzip --vel-compressor szo --xnyzip-linf-bound --xnyzip-tie-sort --rel-eb EPS`. Its encode time sums the reported preprocessing and compression phases, including position corrections, tie sorting, and velocity encoding. Its decode time includes writing the reconstructed HDF5 file. The HACC input adapter creates a small HDF5 descriptor referencing the raw files before these phases. APZ used three field workers. CPU codec runs used `OMP_NUM_THREADS=4`.
