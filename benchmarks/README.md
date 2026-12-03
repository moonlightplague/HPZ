# HPZ phase-two validation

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

Build the optional in-memory runner.

```sh
cmake -S . -B build -DHPZ_BUILD_BENCHMARKS=ON
cmake --build build
build/hpz_bench data/EXASKY-HACC-data-medium-size 100663296 6 rel 0.001 high token 0 5 host 3
```

Host mode keeps raw inputs and outputs in memory and exercises HPZ's pinned
pipeline when using multiple streams and chunks. Device mode records
synchronized CUDA-event API spans with the input and output arrays on the GPU.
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
one mass per row in the same units. An identity case verified the ratio
calculation. A paired halo comparison is pending. The native HyperMillennium
HM1 snapshot and its original FoF catalog are available locally. The exact
OuterRim and NewWorlds cuts remain unavailable. The RTX 5090 measurements
used shared GPUs.
