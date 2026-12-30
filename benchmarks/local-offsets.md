# Local integer offsets in FAST XYZ

**Keep local offsets opt-in.** The largest compression gain was on HACC
at `1e-3`. The archive shrank from 53.49 MB to 49.90 MB, but GPU archive
throughput fell from 549.7 to 370.9 GB/s. At `1e-4` the same dataset
improved on both measures. Compression rose from 11.96× to 12.25× and
GPU throughput rose from 136.5 to 227.9 GB/s. Host encode throughput
rose more modestly, from 14.42 to 15.24 GB/s.

Across all 12 dataset and target pairs, the local encoder met the
coordinate bounds. Maximum errors on each axis matched the original
encoder, and XYZ PSNR agreed to six decimal places. The compression
ratio increased in nine pairs. It fell at `1e-2` on all three datasets,
where eight extra bytes per tile represent a larger share of the archive.
XnYGZip met every requested bound. GPZ exceeded all three axis targets
in every pair, so comparisons against GPZ involve different error guarantees.

[Absolute rates, archive sizes, PSNR and external baselines (CSV)](results/local-offsets.csv)

## Change relative to the original HPZ encoder

Positive percentages indicate higher compression ratios or throughput.
The 32-bit column estimates the proportion of local tiles using narrow keys.

| Dataset | Target | 32-bit tiles (est.) | CR | Device | Kernel | Host encode | Host decode |
|:---|---:|---:|---:|---:|---:|---:|---:|
| HACC | 1e-02 | 100.0% | -0.78% | -35.09% | -31.78% | -3.62% | -0.36% |
| HACC | 1e-03 | 100.0% | +7.19% | -32.53% | -30.07% | -1.33% | +0.80% |
| HACC | 1e-04 | 34.1% | +2.45% | +67.00% | +67.98% | +5.74% | +2.26% |
| HACC | 1e-05 | 21.6% | +1.30% | +61.85% | +62.44% | -3.70% | +1.90% |
| HM1 | 1e-02 | 100.0% | -4.98% | — | — | — | — |
| HM1 | 1e-03 | 100.0% | +1.51% | — | — | — | — |
| HM1 | 1e-04 | 4.8% | +0.80% | — | — | — | — |
| HM1 | 1e-05 | 0.0% | +0.54% | — | — | — | — |
| EXAALT | 1e-02 | 100.0% | -0.10% | -20.36% | -26.08% | -0.13% | -2.11% |
| EXAALT | 1e-03 | 100.0% | +0.30% | -19.13% | -23.63% | -16.73% | +8.55% |
| EXAALT | 1e-04 | 0.0% | +0.15% | +50.79% | +63.78% | +3.38% | -3.67% |
| EXAALT | 1e-05 | 0.0% | +0.04% | +43.07% | +60.07% | -3.21% | -3.48% |

![Device throughput on the two datasets with complete timings](figures/local-offsets-device.png)

Both encoders already use 32-bit keys at the two looser bounds. The
local path adds reductions and base storage there. At the tighter bounds
the original encoder switches to a 64-bit sort. The new implementation
accelerated device compression even on EXAALT, where the estimated share
of narrow tiles was zero. The sorter change and reduced radix pass count
can both affect speed. The results do not isolate the cost of offsets alone.

![Bitrate and XYZ PSNR. The two HPZ curves nearly overlap.](figures/local-offsets.png)

## Timing limitations

Another workload occupied both GPUs during the local HM1 host run. The
full round trip completed, but the device run ran out of memory. Dashes
omit those timings and the affected host measurements. The full HACC and
EXAALT comparisons completed before contention began.

For a separate sorter check, I ran Global, Local and Control in rotating
order on the first 4,194,304 HACC and HM1 rows and all of EXAALT, three
times each under contention. The controls reproduced the original error
maxima and added exactly eight bytes per tile. The [trial rates](results/local-offsets-contended.csv)
varied too widely for a reliable performance comparison. For example,
the same HACC global baseline at `1e-4` ranged from 6.96 to 18.57 GB/s.
These measurements are excluded from the main table and plots.

## Measurement details

All runs used GPU 0 (GeForce RTX 5090), CUDA 12.8, SM 120 Release builds,
16 OpenMP threads and the complete float32 XYZ inputs from the
[three-dataset suite](xyz-suite.md). Each target is relative to each axis
range. The measurements use one warm-up followed by five repetitions.
Rates are decimal GB/s based on 12 input bytes per point and median time.

- **Global** is HPZ at `3d4afa6`, with FAST, 4096-row tiles and Golomb coding.
- **Local** keeps the same grid and translates integer coordinates by each
  tile's three minima. The encoder checks the translated maximum Morton
  width and selects a 32-bit or 64-bit sort. Both use 512 threads and
  six-bit radix digits. This differs from the original CUB block sort.
- **Control** uses the new sorter with global keys and global bit width.
  It skips local reductions and writes zero bases to retain the same
  archive layout and overhead. Only the device benchmark runs for this
  diagnostic. Compare Local to Control to assess the benefit of localization.
- XnYGZip (`80fe1ac`) and GPZ (`27be4e6`) use the XYZ suite adapters and
  decoder checks. The GPZ decoder patch affects only the build copy.
  Their quality checks do not provide comparable standalone decode timings.

Host encode and HPZ decode include transfers and CPU work, excluding disk
I/O. Decode writes to preallocated host arrays and excludes verification.
Device compression starts after range calculation and ends with a complete
GPU archive. It includes intervening host work and transfers. Kernel rates
use the union of active kernel intervals during a separate host compression
run profiled with Nsight Systems 2026.4. These two measurements cover
different operations. Sizes, bitrate and PSNR use host archives except for
the device-only control. Each HPZ device package was also checked byte for
byte against host packaging from device inputs.

The estimated percentage of tiles fitting a 32-bit key uses each tile's
float32 coordinate extrema and the first quantization candidate, before
any per-value bound repair. X and Y can each occupy 11 interleaved bits,
Z can occupy 10. These estimates are independent of the timing runs.

## Reproduce

Run from the HPZ root with the XYZ suite inputs and dependencies, including
the HM1 export at `build/xyz/HM1`, NumPy and Matplotlib. Use fresh build
directories. The two temporary source trees keep the working tree intact.
The reference needs the new timing harness with the new API field removed.

```bash
set -eu
export GPZ_DIR=$(realpath ../GPZ) XNYGZIP_DIR=$(realpath ../XnYGZip)
mkdir -p build/ref-src build/control-src
git archive 3d4afa6 | tar -x -C build/ref-src
git archive HEAD | tar -x -C build/control-src
cp benchmarks/xyz/{measure.cu,device_measure.cuh} build/ref-src/benchmarks/xyz/
sed -i '/options.local_offsets =/d; s/options.local_offsets || //g' \
    build/ref-src/benchmarks/xyz/{measure.cu,device_measure.cuh}
patch -d build/control-src -p1 < benchmarks/xyz/global-sort-control.patch
out=$PWD/build
(cd build/ref-src && XYZ_BUILD_DIR="$out/local-ref" bash benchmarks/xyz/build.sh)
(cd build/control-src && XYZ_BUILD_DIR="$out/local-control" bash benchmarks/xyz/build.sh)
XYZ_BUILD_DIR="$out/local-new" bash benchmarks/xyz/build.sh
CUDA_VISIBLE_DEVICES=0 python3 -B benchmarks/xyz/local_offsets.py --run
```

To regenerate the published set of comparisons from existing raw measurements,
run `python3 -B benchmarks/xyz/local_offsets.py --no-control --quality-only HM1`.
The full run above also collects the missing HM1 timings and full-size control
when enough GPU memory is available.
