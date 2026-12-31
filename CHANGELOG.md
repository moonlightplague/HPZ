# Changelog

## Unreleased

- Publish the full optimized six-field rerun with before-and-after GPU,
  kernel and host throughput, quality checks and compression ratios.

- Test the v1 Lorenzo tie order with collocated particles, distinct
  velocities and a partial final tile using independent row verification.

- Document automatic entropy selection, v1 ordering, GPU workspace
  requirements and the unchanged six-field comparison protocol.

- Select Golomb automatically for six-field FAST at tile size 4096 while
  preserving explicit Token, HIGH and XYZ behavior. Reduce K decoder
  scratch and directly reconstruct slices with no velocity gaps.

- Skip constant radix digits, narrow sorted multiset cells and use a
  32-bit warp selector and packed scan for Lorenzo residuals. Decode
  four deltas per thread and avoid local copies of velocity parameters.

- Pack six-field FAST Golomb archives and compute v1 checksums on the GPU.
  Reuse device storage, combine velocity planning and writing, and carry
  tile-local row indices in the Lorenzo sort. Test against chunked encoding.

- Publish the 36 six-field measurements on full HACC, HM1 and EXAALT,
  with compression ratios, PSNR, bound checks and host, GPU and active
  kernel throughput. Verify the EXAALT rerun against the published data.

- Add a six-field benchmark with row-preserving XnYGZip and GPZ adapters,
  a shared velocity coder and per-field quality checks. Share the runner,
  HM1 export, timing and reporting code with the XYZ suite.

- Refresh the 36 device measurements, plot and report with the XYZ range
  scan excluded. Preserve a link to the previous timing definition.

- Start XYZ device timing after the global range scan for HPZ, XnYGZip and
  GPZ. Mark the timing boundary in reports and reject incompatible samples.

- Publish GPU input to GPU archive timings and reconstruction checks for
  the full HACC, EXAALT and HM1 snapshots with four per-axis tolerances.

- Time complete device-to-device XYZ packages with synchronized CUDA events,
  a wall-clock cross-check and byte comparisons against host-staged HPZ.

- Add a reusable device-output compressor for FAST XYZ with GPU tile
  compaction and IEEE CRC32. Verify byte equality with the existing writer.

- Record 36 verified XYZ benchmark measurements on the RTX 5090 and
  support plotting local three-dataset runs without replacing earlier figures.

- Add a single command to build, time and verify HPZ FAST, XnYGZip and GPZ
  on selected full XYZ datasets, with separate kernel and host-to-host rates.

- Record the full HACC resident benchmark matrix and add a runner that checks
  entry points, pool targets and compressed sizes across configurations.

- Use the portable range scan in ThreadSanitizer builds to avoid calling
  instrumentation during GCC CPU dispatch before the runtime initializes.

- Benchmark the public compression API by default. Allow explicit CLI pool
  reuse and record the entry point and requested threshold in each result.

- Overlap FAST XYZ range measurement with the first upload on multi-stream
  inputs larger than one batch. Partition large CPU scans across rows and
  restore GCC vectorization without the OpenMP dependency.

- Join output preparation before committing a pending chunk checksum, including
  when the next chunk is the last in the file.

- Prepare large host output buffers in parallel while the GPU encodes data,
  and write compressed streams directly into the prepared storage.

- Enable libdeflate CRC32 on Linux when only its runtime library is installed,
  and report the selected CRC32 implementation during CMake configuration.

- Select Token coding before writing HIGH position and velocity-gap streams,
  avoiding the Golomb writes and metadata transfers when Token wins.
- Parallelize large six-field host range scans by partitioning the input rows.

- Specialize 1024-particle FAST XYZ tiles for regular grids and accelerate
  Golomb code selection with native warp reductions on Ampere and newer GPUs.

- Default compression to FAST and Token. Select HIGH with `--high` and
  Golomb coding with `--entropy golomb`.

- Record HACC single-upload timings, copy counts and output equivalence for FAST and HIGH.
- Upload host fields once for compression. Reuse GPU input across range
  reduction and encoding, or scan on the CPU before streaming large inputs.
  Skip downloads of Golomb metadata replaced by token coding and test both
  input paths, transfer counts and allocation fallback.
- Default to FAST compression and add `--high` to select HIGH in the CLI.
- Publish full-snapshot XYZ results and plots for HPZ FAST, XnYGZip and GPZ.
  Correct the bounds of GPZ's 3-D decoder in the benchmark build.
- Extend the XYZ runner to HACC, HM1 and EXAALT, export HM1 positions without
  IDs or velocities and check decoded coordinates after inverse scaling.
- Compare optimized FAST XYZ with HIGH and XnYGZip on the full HACC medium
  snapshot and record matching files and GPU timings for device inputs.
- Speed up FAST XYZ encoding for 1,024-point tiles, keep code selectors in
  shared memory and use native CUDA warp reductions for Golomb planning.
  Scan host FAST position ranges before upload and test host and device
  equivalence, partial tiles and exception retries.
- Plot HACC XYZ bitrate, PSNR and compression throughput, and report measured
  transfer volumes and target compliance in a 12-row comparison.
- Measure HACC XYZ compression for XnYGZip, GPZ and HPZ, including ordered
  reconstruction errors, host-to-host latency and GPU kernel intervals.
- Record HPZ CPU profiles, the GPZ reference, HACC before-and-after timings,
  byte comparisons, and error-bound and kernel-throughput checks.
- Generate v1 stream size tables in existing CUDA kernels and use libdeflate
  for chunk CRC32 when available, with a zlib fallback.
- Transfer compressed payloads directly between the GPU and HPZ file, estimate
  file capacity, and avoid per-call pinned staging for host fields.
- Report per-call process CPU and wall times alongside the resident benchmark timings.
- Implement positions-only HIGH compression and decompression with CUDA, strict
  position bounds, checksummed HPZ v1 files, and random-access chunk decoding.
- Add the C++ API, command-line tool, and GPU regression tests.
- Record HACC prefix hashes and document the build, CLI, and validation.
- Add six-field HIGH compression using Hilbert velocity multisets and the
  Lorenzo fallback, with lossless exception patches and order-aware verification.
- Record six-field HACC golden streams and the full-snapshot verification results.
- Encode K velocities in particle-superblock slices with fused planning,
  writing, and decoding. Continue to read packed K files from M2.
- Vectorize GPU range and position decode and pipeline chunks across CUDA
  streams with pinned host staging.
- Reduce slice dispatch and residual scan overhead, reuse input buffers across
  chunks, and document file compatibility and shared-GPU throughput.
- Add FAST tile-local compression with fused quantization, radix sorting,
  position coding, and K-scheme velocity planning. Add FAST v1 records,
  tile-aware verification, and the `--fast` and `--tile` CLI options.
- Tune the default 32-bit position tile and document full HACC validation
  and kernel throughput.
- Add opt-in canonical token Huffman coding for HIGH position streams and
  K-scheme velocity gaps, with per-stream size selection and v1 compatibility.
- Add order-aware error and storage statistics, HACC benchmark runners, and
  power-spectrum and halo-catalog comparison tools.
- Record the full HACC benchmark matrix, device and host throughput samples,
  reference codec results, and power-spectrum measurements.
- Add a cuSZp2 HACC baseline runner and record compression ratios, strict
  per-field error checks, and CUDA-event samples for both encoding modes.
- Export native HyperMillennium snapshots as six ID-free float32 fields and
  generate periodic friends-of-friends halo mass catalogs for science checks.
- Record the HM1 power spectra and paired halo mass functions, including the
  increase in small reconstructed groups at relative `1e-3`.
- Record the seven supported HM1 compression bounds across both modes and
  document the signed 16-bit velocity limit at `rel-min 1e-5`.
- Streamline the README and move CLI, API, compression method, and validation
  details into linked guides under `docs/`.
- Compare full HACC position and six-field codecs at four relative error
  targets, including total compressed size, file throughput, and bound checks.
- Add GPU kernel throughput to both HACC codec tables and label the existing
  file-to-file rates as I/O throughput.
