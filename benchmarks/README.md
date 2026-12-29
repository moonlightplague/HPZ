# HPZ phase-two validation

## Compare HPZ FAST, XnYGZip and GPZ

### Device input to complete device archive

See the [RTX 5090 results and comparison plot](xyz-device.md).
Use the source trees and data paths from the XYZ comparison below.
The device benchmark does not require Nsight Systems.

```sh
CUDA_VISIBLE_DEVICES=0 bash benchmarks/xyz/throughput.sh --device HACC EXAALT HM1
python3 -B benchmarks/xyz/plot_suite.py --device-dir build/device-throughput
```

The first command builds the encoders, records the environment, runs and
verifies the full snapshots, then writes `device.md`, `device.csv` and
`device.json` under `build/device-throughput`. Without dataset arguments it
runs HACC alone. The optional Matplotlib command requires all three datasets.

For each measurement the driver uploads the original float32 columns and
computes the XYZ extrema on the GPU. **Timing starts after the range scan**
and its min/max transfer and validation. The first completed scan triggers
the CUDA start event and the wall timer. This also covers the scan inside
both HPZ entry points. A retry cannot reset the timer.

The measured interval includes bound calculation, coordinate scaling,
codec-specific sampling, CPU work, kernel launches, allocations after the
scan, intermediate copies, synchronization and complete archive assembly.
The driver waits for all streams before recording the stop event. File I/O,
the initial upload, final download and verification are excluded. The rate
is `12 × points / (median event milliseconds × 1,000,000)` in decimal GB/s.

Each dataset and target has one warm-up and five timed samples with reusable
buffers. The first interval is reported separately using the same timing
boundary. The synchronized wall clock provides a cross-check. The device
reports mark `range_scan_timed` as false to distinguish earlier measurements
that included the global XYZ scan.

- HPZ FAST uses [DeviceCompressor](../docs/usage.md#device-input-and-device-archive)
  with 1,024-point tiles, Golomb coding and 33,554,432-point chunks.
  The baseline uses `hpz::compress` on device input and uploads its host
  archive to the same endpoint. The verifier compares the optimized archive
  with the reference bytes and runs the standard decoder.
- XnYGZip calls upstream `compress_device` for the full snapshot. The benchmark
  packs its XNG2 header and 16-bit block sizes immediately before the payload.
  GPZ overwrites its input with a complete device archive. Both packages
  include a 24-byte prefix containing three float64 inverse scale factors.
  The decoder checks use the downloaded prefix, tables and payload.
- All codecs compute coordinate ranges on the GPU on every call. XnYGZip
  and GPZ accept one tolerance. Their timed adapters scale Y and Z on the
  GPU for HACC and EXAALT. HM1 needs no scaling. The benchmark compares
  requested per-axis bounds, so these rates include work that a native
  single-absolute-bound benchmark could omit.

### Host-to-host and active kernel measurements

Run the XYZ compression benchmark from the HPZ root. The default command
uses all 280,953,867 HACC medium points. The second command adds EXAALT
and HyperMillennium HM1.

```sh
bash benchmarks/xyz/throughput.sh
bash benchmarks/xyz/throughput.sh HACC EXAALT HM1
```

Use the [HPZ build dependencies](../README.md#installation), Python 3,
GNU patch, OpenMP, and NVIDIA Nsight Systems (`nsys`). Place [XnYGZip at
80fe1ac](https://github.com/Karshilov/XnYGZip/tree/80fe1acd87150d27b8b6b70cf0dfe4bbc2b2d969)
and [GPZ at 27be4e6](https://github.com/hpdslab/GPZ/tree/27be4e61c80cdf0e975355ddcc28bb46b8ac4c7d)
in sibling directories named `XnYGZip` and `GPZ`. Both checkouts stay
read-only. The default build targets an RTX 5090 with CUDA 12.8. Use
`bash benchmarks/xyz/throughput.sh --help` for GPU, compiler and path overrides.

Each dataset needs its full `xx.f32`, `yy.f32` and `zz.f32` columns.
See the [dataset paths](xyz-suite.md) and [codec settings](xyz-suite.md#codec-settings-and-verification).
If the HM1 export is absent, the runner uses NumPy to export snapshot 7.

The runner writes `throughput.md`, `throughput.csv`, `throughput.json` and
`environment.txt` under `build/fast-throughput`. Choose a different
`XYZ_BUILD_DIR` to retain previous runs. Host-to-host GB/s includes CPU
work, scaling, transfers and synchronization, excluding disk I/O. Kernel
GB/s counts active CUDA intervals from a separate trace. Each rate uses
12 raw bytes per point and the median of five encodes after one warm-up.
Check `axes_over_target` for any coordinate that missed its requested bound.

After running all three datasets, use Matplotlib to plot the local results.
This writes `xyz-suite-total.png`, `xyz-suite-gpu.png` and
`xyz-suite-quality.png` beside the measurements.

```sh
python3 benchmarks/xyz/plot_suite.py --throughput-dir build/fast-throughput
```

### Measured XYZ throughput on December 29, 2026

The run used HPZ `6b7212c` on one GeForce RTX 5090, a Threadripper PRO
7985WX, CUDA 12.8 and Nsight Systems 2026.4.1. The FAST configuration
uses 1,024-point tiles and Golomb coding. The host timer includes the
16-thread input adapter for XnYGZip and GPZ. Verification uses a local
GPZ decoder correction. The timed GPZ encoder is unchanged.

At a relative target of `1e-3` per axis, the median host-to-host compression
rates in GB/s were

| Dataset | HPZ FAST | XnYGZip | GPZ |
|:---|---:|---:|---:|
| HACC | **20.44** | 12.54 | 13.19 |
| EXAALT | **14.23** | 8.91 | 10.29 |
| HM1 | **19.58** | 10.69 | 11.83 |

HPZ FAST had the highest median host-to-host rate in 11 of 12 cases.
GPZ led on HM1 at `1e-4` by 0.10 GB/s and led active kernel throughput
in eight cases. HPZ FAST and XnYGZip met every bound. GPZ exceeded the
bound on all three axes in each case by up to 0.523% of the requested
tolerance. The five EXAALT timings varied enough that small differences
in their medians should be treated cautiously.

See the [36 results](results/fast-xyz-throughput.csv),
[individual times, transfer volumes and errors](results/fast-xyz-throughput.json),
[host-to-host plot](figures/fast-xyz-host.png) and
[active kernel plot](figures/fast-xyz-kernels.png).

## Earlier measurements

See the [single-upload comparison](single-upload.md) for host compression
timings, transfer counts and memory use on HACC medium.

The [three-dataset XYZ benchmark](xyz-suite.md) compares HPZ FAST, XnYGZip and
GPZ on full HACC, HyperMillennium HM1 and EXAALT snapshots. It includes
bitrate–PSNR, GPU throughput and host-to-host throughput plots. The earlier
[HACC XYZ comparison](hacc-xyz-comparison.md) also covers HPZ HIGH.

Token mode raised the HIGH compression ratio on the full SDRBench HACC medium
snapshot from **16.5273× to 17.2115×** at per-field relative bound `1e-3`. That
is a **4.14% increase** in compression ratio. Both runs verified all
280,953,867 particles against their original rows. The [comparison report](results/hacc-rel1e-3.json)
includes per-field maximum error, PSNR, and position, velocity, and metadata
bytes. The six decoded fields also matched byte for byte between entropy modes.

## Reproduce the codec matrix

The runner covers position absolute bounds 0.25 and 0.025, relative bounds
1e-2 through 1e-4, and group-minimum relative bounds 1e-3 through 1e-5. It
repeats compression and decompression, then runs strict order-aware verification
with per-field metrics. File end-to-end timings include input and output I/O.

The [HIGH matrix](results/hacc-medium-high.json) and
[FAST matrix](results/hacc-medium-fast.json) each cover both entropy modes
at all eight bounds on the full HACC snapshot. The matrix files report one
file end-to-end sample per configuration on shared GPUs.

```sh
python3 benchmarks/hacc.py build/hpz data/EXASKY-HACC-data-medium-size \
  --output hacc.json
```

Use `--case`, `--mode`, and `--entropy` to select runs or `--prefix` for a
smaller dataset. Use `--reference` to attach a recorded baseline JSON report.
Position and velocity byte counts include their stream data and exceptions.
Position bytes also include the tile side tables. File and chunk headers,
directories, and stream tables count toward metadata bytes.

The six-field comparisons use equally sized raw float32 files for all six
fields. Supply converted snapshots in the same layout for other datasets.
Recorded HACC references for GPZ, LCP, and XnYZip are available in
`research/hacc_xyz_results.json` and can be regenerated with
`research/benchmark_hacc_xyz.py` using explicit codec binaries. APZ's
`experiments/hacc_linf_bound.md` records **15.5254×** for the strict
six-field 1e-3 XnYZip/SZo configuration. The
[reference report](results/hacc-references.json) records these earlier results.
The positions-only references below use payload bytes and the recorded
axis-bound checks.

| Reference | Payload ratio at 0.25 | Values over bound | Payload ratio at 0.025 | Values over bound |
| --- | ---: | ---: | ---: | ---: |
| GPZ | 50.43× | 10 | 8.60× | 406,473 |
| LCP | 215.82× | 0 | 17.92× | 0 |
| XnYZip | 232.24× | 760 | 18.75× | 54,554 |

## cuSZp2 baseline

The [cuSZp2 report](results/hacc-cuszp2.json) covers the same eight bounds and
all 280,953,867 HACC particles using plain and outlier encoding. Each run
compresses the original, unsorted float32 fields separately. Ratios use the
compressed payloads from the cuSZp CLI. The report includes the requested
double-precision bound and the float32 bound passed to the codec, rounded down
when needed. It checks each decoded row in double precision and counts values
above the requested bound.

| Bound | cuSZp2 plain | cuSZp2 outlier | Values over bound in each cuSZp2 mode | HPZ HIGH token |
| --- | ---: | ---: | ---: | ---: |
| Positions, abs 0.25 | 3.70× | 11.37× | 0 | 211.47× |
| Positions, abs 0.025 | 2.66× | 5.98× | 127,627 | 18.33× |
| Six fields, rel 1e-3 | 4.14× | 7.30× | 4,530 | 17.21× |
| Six fields, rel 1e-4 | 2.89× | 4.31× | 130,847 | 6.10× |

HPZ HIGH token ratios include file metadata. Every HPZ run passed strict
verification.

Build [cuSZp V2.0.1](https://github.com/szcompressor/cuSZp/releases/tag/cuSZp-V2.0.1)
at commit `240240b2f8cc3984236c6cea1f18658ef535a81c` with its example CLI.
For the RTX 5090, set `CMAKE_CUDA_ARCHITECTURES` to `120` in the cuSZp
checkout and build with CUDA 12.8. With NumPy installed, run the suite from
the HPZ checkout.

```sh
CUDA_VISIBLE_DEVICES=0 python3 benchmarks/cuszp2.py /path/to/cuszp/install/bin/cuSZp \
  data/EXASKY-HACC-data-medium-size --output hacc-cuszp2.json
```

The CUDA-event samples come from cuSZp's resident CLI phases on a shared
RTX 5090. Each field has one compression and one decompression sample.

## Resident throughput

The [CPU overhead report](cpu-overhead.md) compares process CPU time, wall
time and kernel throughput before and after the transfer and metadata changes.

Build the optional in-memory runner.

```sh
cmake -S . -B build -DHPZ_BUILD_BENCHMARKS=ON
cmake --build build
build/hpz_bench data/EXASKY-HACC-data-medium-size 100663296 6 rel 0.001 high token 0 5 host 3
```

The runner calls the public `hpz::compress` API by default. After the stream
count, pass `api` explicitly or `cli` to use the CLI's [CUDA pool policy](../docs/usage.md#cuda-memory-pool-reuse)
for both warm-up and measurement. Both choices exclude file I/O. The JSON
records `entry_point` and `pool_target_bytes`. A zero target leaves the
caller's configuration alone. A positive target requests a minimum release
threshold for the duration of compression.

For a paired comparison of the two entry points, run

```sh
for entry in api cli; do
  build/hpz_bench data/EXASKY-HACC-data-medium-size 280953867 6 rel 0.001 fast token 0 5 device 1 "$entry"
done
```

Host mode keeps raw inputs and outputs in memory and uses pageable
arrays. Each sample includes process CPU time across workers (`*_cpu_ms`) and
elapsed wall time (`*_wall_ms`). Both exclude dataset loading and warm-up. Device mode records
synchronized CUDA-event API spans with the input and output arrays on the GPU.
Both modes return compressed bytes to host memory.

### HACC regression measurements

Run the [resident matrix](resident_matrix.py) to compare FAST and HIGH on
XYZ and all six fields. It checks the default entry point, pool policy and
archive size consistency. It reports median times and decimal GB/s with
Token entropy and a per-field relative bound of 0.001.

```sh
python3 benchmarks/resident_matrix.py build/hpz_bench data/EXASKY-HACC-data-medium-size > resident.csv
```

The [reference CSV](results/hacc-resident.csv) covers all 280,953,867 HACC
medium particles on an RTX 5090 and Threadripper PRO 7985WX at `530b0b0`.
The Release build used CUDA 12.8, architecture 120 and libdeflate. Each
case ran one warm-up and five samples. Compare the same entry point and
stream count across builds. For example, six-field FAST device compression
reached 60.90 GB/s with the public API and 66.75 GB/s with the CLI pool policy.

In a separate host XYZ FAST comparison, each build ran two batches of three
samples with a warm-up per batch and reversed build order on the second pass.
The split scan recovered throughput at the expense of additional CPU time.

| Revision | Wall ms | Process CPU ms | GB/s |
|---|---:|---:|---:|
| dev `435a30b` | 170.48 | 405.30 | 19.78 |
| Full input staging `e7f73d0` | 186.22 | 196.85 | 18.10 |
| Split scan `614cb94` with the updated runner | 160.47 | 413.00 | 21.01 |

### Kernel measurements

To measure kernel time, profile the device benchmark with Nsight Systems and
sum the GPU kernel durations within each marked phase.

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o token-device \
  build/hpz_bench data/EXASKY-HACC-data-medium-size 33554432 6 rel 0.001 high token 0 5
nsys export -t sqlite token-device.nsys-rep
python3 benchmarks/kernel_times.py token-device.sqlite --raw-bytes 805306368
```

On the first 33,554,432 HACC particles at per-field 1e-3, five samples on a
shared RTX 5090 gave these median kernel rates.

| Entropy mode | Compress | Decompress |
| --- | ---: | ---: |
| Golomb | 124.9 GB/s | 468.3 GB/s |
| Token | 104.3 GB/s | 188.0 GB/s |

The [device samples](results/device-rel1e-3.json) include both kernel times and
CUDA-event API spans. The [host samples](results/host-rel1e-3.json) cover
100,663,296 particles and three streams at the same bound. The host medians
were 1.138 GB/s compression and 1.428 GB/s decompression for Golomb, and
1.129 GB/s and 1.403 GB/s for token coding.

## Power spectrum and halo mass function

The [1e-3](results/power-1e-3.json) and [1e-4](results/power-1e-4.json) power
reports compare the full input and verified token reconstructions. They use
cloud-in-cell mass assignment on a 64×256×256 mesh, treating the
64×256×256 HACC cut as periodic. The reported powers retain the CIC window and
shot noise with the same treatment for both inputs.

| Per-field relative bound | Maximum absolute change across shells | Maximum below `k = 1` |
| --- | ---: | ---: |
| 1e-3 | 14.273% | 1.487% |
| 1e-4 | 0.156% | 0.0142% |

Both maxima occur in the last shell near `k = 3.13`, just below the mesh
Nyquist frequency. The report contains every measured shell and its mode
count.

```sh
python3 benchmarks/science.py data/EXASKY-HACC-data-medium-size decoded \
  --box 64,256,256 --mesh 64,256,256 --output power.json
```

To add the halo mass-function ratio, supply catalogs produced by the same halo
finder with `--original-halos` and `--decoded-halos`. Each catalog must contain
one mass per row in the same units. The exact OuterRim and NewWorlds cuts
remain unavailable. The RTX 5090 measurements used shared GPUs.

## HyperMillennium HM1

HM1 snapshot 7 at redshift 6.550993 has 531,441,000 particles in a periodic
121.5 Mpc/h cube. Export all 32 nonempty native partitions in rank order and
omit IDs. The export scales native integer positions to float32 Mpc/h and
writes float32 velocities in their original units. The box length
`2131203619` in integer units comes from the snapshot's FoF log. Converting
the positions added at most `3.82e-6` Mpc/h of rounding error. HPZ error
checks compare against the exported float32 fields.

```sh
python3 benchmarks/hypermillennium.py data/new_data/snapshot_7/cfg_7.0 HM1 \
  --box-int 2131203619
python3 benchmarks/hacc.py build/hpz HM1 --repeats 1 --output hm1.json \
  --case abs-025 --case abs-0025 --case rel-1e-2 --case rel-1e-3 \
  --case rel-1e-4 --case rel-min-1e-3 --case rel-min-1e-4
```

The [HIGH report](results/hm1-high.json) and [FAST report](results/hm1-fast.json)
record both entropy modes at seven supported bounds. All 28 configurations
passed strict verification. HIGH token reached **10.98×** at relative
`1e-3`, up from **10.39×** with Golomb. Both modes rejected `rel-min 1e-5`
with either entropy coder. The minimum `vy` would require a grid index of
approximately −34,296 at that bound. The timing samples used
shared RTX 5090 GPUs.

For the science checks, decode HIGH token streams at per-field relative
`1e-3` and `1e-4`. Use periodic CIC on a 256³ mesh and apply the same periodic
friends-of-friends search to the exported original and both reconstructions.
The native FoF log specifies a 20-particle minimum and an integer linking
length of 526,223, equivalent to approximately 0.03 Mpc/h. Halo masses use
the native particle mass of `291417000` solar masses/h.

An independent hfof run at commit
`f01964b272843dbceb7b19b52e35c91f667c5863` reproduced all 80,777 original
halo masses from the exported data and all 4,151,621 masses at `1e-3`. The
supplied native FoF catalog records
84,466 groups and a markedly different massive tail. The mass-function ratios
below use the paired catalogs computed from the benchmark input and the HPZ
reconstructions. [hfof source](https://github.com/pec27/hfof)

| Relative bound | Max power change | Max at `k < 1 h/Mpc` | Decoded halo groups |
| --- | ---: | ---: | ---: |
| [1e-3](results/hm1-science-1e-3.json) | 17.860% | 0.365% | 4,151,621 |
| [1e-4](results/hm1-science-1e-4.json) | 0.293% | 0.00394% | 87,714 |

Relative to the original 80,777 groups, the `1e-3` reconstruction produced
51.4 times as many groups. About 85% of the reconstructed groups have
20–34 particles. The `1e-4` reconstruction increased the group count by
8.59%. The reports retain each power shell and each logarithmic halo mass
bin.

```sh
c++ -O3 -std=c++17 -fopenmp benchmarks/halo_catalog.cpp -o halo_catalog
build/hpz -x -i HM1 -o hm1.hpz --high -m rel -e 1e-4 --entropy token
build/hpz -d -i hm1.hpz -o hm1-decoded -v HM1
for snapshot in HM1 hm1-decoded; do
  OMP_NUM_THREADS=12 ./halo_catalog "$snapshot" "$snapshot-masses.txt" \
    121.5 0.029999993398096798 291417000 20
done
python3 benchmarks/science.py HM1 hm1-decoded --box 121.5,121.5,121.5 \
  --mesh 256,256,256 --original-halos HM1-masses.txt --decoded-halos hm1-decoded-masses.txt \
  --output hm1-science-1e-4.json
```
