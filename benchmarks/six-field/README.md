# Six-field comparison

The [results summary](SUMMARY.md) compares HPZ FAST with two benchmark
extensions of XnYGZip and GPZ. The baseline names in the CSV and JSON
identify the underlying position codec. **Both baselines include the same
GPU velocity encoder and decoder.** Their six-field results describe these
specific extensions. They do not measure upstream six-field support.

## Comparison rules

Each codec starts with the same six float32 columns in snapshot order.
Each must return a set of complete particle rows in its own order. IDs
and restoration of input order are outside the task. For each field
`f`, the allowed absolute error is `target × (max(f) − min(f))` over the
entire snapshot. Targets are `1e-2`, `1e-3`, `1e-4` and `1e-5`. Checks use
original units, including any roundoff from scaling and reconstruction.

HPZ uses six-field FAST defaults with 4,096-particle tiles,
33,554,432-particle chunks, three configured streams and automatic
entropy selection. This configuration now uses Golomb. The earlier
[Token run](https://github.com/moonlightplague/HPZ/tree/444e5ad/benchmarks/six-field)
used the same benchmark driver. No baseline patch or setting changed.
The comparison gives each codec the same input, output contract and
error budget while retaining its own position coder.

### What changed in HPZ

- [Joint tiles](../../src/joint_tiles.cuh) skip constant radix digits.
  When full position and velocity keys fit together, the sorter narrows
  the position keys after sorting. Each velocity slice generates its
  symbols once and reuses them to choose codes and write the payload.
  Golomb avoids building token histograms and decoding token tables.
- Wider keys use a tile-local row number and one high Hilbert bit for
  ties. Only the order within a cell changes. All velocity axes keep
  their full quantized precision. The GPU gathers each axis and packs
  its first differences in the same kernel. The v1 header describes this
  order to existing decoders. See the [coding details](../../docs/method.md).
- The [device writer](../../src/joint_archive.cuh) scans stream sizes,
  compacts slots and computes per-chunk CRC32 on the GPU. The CPU still
  constructs the small v1 directory and chunk headers. The device API
  reuses storage. Host compression stages these inputs and downloads
  the finished archive. The [API guide](../../docs/usage.md#device-input-and-device-archive)
  describes workspace requirements and fallbacks.

### Keeping positions and velocities together

Sorting the position and velocity triples independently would destroy
their association. Instead the [build](build.sh) patches copies of the two
XYZ encoders to expose the source row for every output row within each
1,024-particle tile. The external checkouts are read-only inputs.

- [GPZ](gpz-order.patch) carries a 10-bit source index in the unused upper
  bits of each radix-sort value. It removes the index before packing the
  relative positions. Segment sizes are 2, 2, 32 and 64 in target order.
  The [XYZ decoder fix](../position-only/xyz/gpz-decoder.patch) also applies
  here. It stops a prefix sum at the last valid cell.
- [XnYGZip](xny-order.patch) carries the index with each residual through
  candidate sorting and the winning candidate cache. Flat cells now sort
  key-value pairs. Raw quantized points, lossless tiles and exceptions
  emit indices in their respective decoder orders.
- The [velocity kernels](velocity.cuh) gather each velocity triple in that
  order. Each axis uses HPZ's float32 step calculation and rounds to the
  nearest integer grid point. For each group of 32 samples the encoder
  chooses the narrower of signed values and first differences after
  zigzag encoding. A byte stores the choice and width. Bit planes store
  the data. A prefix sum of the widths locates the groups on decode.
  The preceding value resets to zero at each group boundary.

The [adapter](adapter.cuh) includes both XYZ and velocity data, a 48-byte
header with row count, split offset, codec flag, two inverse scales and
three velocity steps, all width bytes, alignment padding and native
metadata. XnYGZip includes its 56-byte header and two bytes per tile.
The two adjacent parts of the serialized file can be downloaded from two
separate GPU buffers. The temporary source indices cost time and device
memory during compression. No decoder reads them and no permutation
is stored in the archive.

Both baselines take one absolute XYZ bound. The adapter divides Y and Z
by their range ratios to X before compression and multiplies them back
after decoding. XnYGZip uses its native Euclidean bound of
`target × range(X)` in scaled space, which can give more accurate
individual coordinates. GPZ uses `(target − 1.5e-7) × range(X)` to leave
room for float32 roundoff seen in the XYZ study. This reduces its internal
position tolerance by 0.0015% to 1.5% across the sweep. Both scalar bounds
round down to float32. The reported threshold stays the same for everyone.
The observed checks apply to these inputs and targets. The benchmark
extensions have no general outlier repair mechanism for velocities.

## Measurements and checks

The [driver](measure.cu) uses one warm-up and five timed repetitions per
target and path. Each rate divides `24 × particle count` by the median
duration in decimal GB/s. Disk I/O, HM1 export and verification are excluded.

- **Host compression and decompression** are separately synchronized wall
  times from host input to host output. They include transfers, CPU work,
  scaling, row gathering and packaging as applicable. The adapters reuse
  GPU workspaces and preallocated output columns. HPZ uses the public
  host API, including allocations it makes internally.
- **GPU compression** uses CUDA events with a synchronized wall-clock
  cross-check. It begins after the full six-field GPU range scan and ends
  with all bytes ready for download, including any CPU work, intermediate
  copies, launches and synchronization. The adapters reuse device buffers.
  HPZ returns one contiguous GPU archive. Its metadata transfers, CPU
  header assembly, compaction and CRC kernels all count. None of the
  codecs downloads the final archive within the GPU timing interval.
- **Active kernel rates** come from a separate Nsight Systems run of
  the host path. The [collector](../common/collect.py) takes the union
  of CUDA kernel intervals between synchronized markers. It includes
  range kernels, counts overlap once and excludes markers, copies and gaps.
- **Verification** decodes the final host and GPU archives. The adapters
  check that the source rows form a bijection within each tile, including
  the partial tail. Each output row uses one source row for all six errors.
  HPZ uses its codec-order verifier. The report requires matching package
  sizes, ranges, maxima and sums of squared errors across paths. Profiled
  sizes must also match. A field is flagged if its maximum error exceeds
  its requested bound, with no added tolerance.

CR is original bytes divided by total file bytes. Bitrate is total file
bits per particle. Overall PSNR is `10 log10(6 N / sum(SSE_f / range_f²))`
in dB. Normalizing each field gives equal weight to all six without mixing
physical units. Position and velocity PSNR each use the XYZ convention
`10 log10(N × sum(range_f²) / sum(SSE_f))` within that triple. The CSV also reports each
field's PSNR and the fraction of its error budget used by its largest
absolute error. Flagging uses the unrounded errors in the JSON. The raw
arrays follow the order `x, y, z, vx, vy, vz`.

## Reproduce

Use the [XYZ setup and checkout revisions](../position-only/README.md#reproduce)
and a CUDA GPU with enough memory for the full six-column input and
workspaces. The published run used a 32 GB RTX 5090. HACC and EXAALT
supply `xx.f32`, `yy.f32`, `zz.f32`, `vx.f32`, `vy.f32` and `vz.f32`.
The [HM1 exporter](../common/hypermillennium.py) reads snapshot 7 in rank
order, converts positions as in the XYZ study and copies native float32
velocities in the same order. The six-column export uses 12.75 GB.

```sh
CUDA_VISIBLE_DEVICES=1 python3 -B benchmarks/run.py --six-field
python3 -B benchmarks/run.py --six-field --report-only benchmarks/six-field/results/six-field.json
```

The first command runs the full matrix. Add `--datasets EXAALT` for a small
run. The second command regenerates the CSV and figures from published
samples without CUDA. Both write to `build/six-field/results` by default.
Set `--build PATH` to isolate another run. Use `HM1_DIR` only for an export
with all six columns.
