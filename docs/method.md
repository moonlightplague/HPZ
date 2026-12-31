# Compression method

HPZ compresses finite float32 positions and velocities in independent chunks
that share a global quantization grid. The decoder emits particles in codec
order and preserves the association between the fields of each particle.

## Quantization and error bounds

HPZ derives an absolute error bound for each field from the
[selected bound mode](usage.md#error-bounds). It maps positions to grid cells
and reconstructs them at the cell centers. It rounds velocities to signed
integer multiples of the quantization step. The step is slightly smaller than
twice the bound to account for float32 rounding. The encoder checks each value
against the decoder's reconstruction and stores any finite value that misses
the bound as a lossless exception. Position coordinates support up to 21 bits
per axis, and velocity coordinates use signed 16-bit integers.

## Sorting and coding

A particle's sort key places the Morton code of its position cell above the
Hilbert code of its quantized velocity. Positions-only compression uses the
Morton code alone. Sorting groups particles by cell and orders their
velocities within the cell. HPZ run-length encodes the positions as cell
deltas and run counts.

- **FAST**, the default, sorts tiles independently within each chunk. Its
  tile kernel combines quantization, sorting and position encoding. It also
  plans K-scheme velocity slices except for 4,096-row tiles with 64-bit keys.
- **HIGH** radix-sorts all particles in each chunk.

For 4,096-row K tiles with 64-bit keys, 512 threads rank eight keys each
in six-bit radix passes. The rank and position stages share scratch space.
The rank stage reduces the differing key bits within each warp. Warp
leaders combine them into one shared mask, so every pass can test for a
constant digit without a separate block vote.
After sorting, the joint GPU writer keeps only the 32-bit position
parts in shared memory to encode runs. It passes the next
kernel one 32-bit word per row, with a full Hilbert key of at most 30 bits
and the cell-start flag in bit 31. Slice boundaries remain implicit.
A second kernel generates the velocity symbols once, chooses codes and
writes slices from the same shared buffer.
If any quantized value needs repair, the general encoder handles neighboring
candidates and lossless exceptions.

For 1,024-point positions-only tiles whose grid span and reciprocal steps
fit in float, a CUDA block ranks four Morton keys per thread in six-bit
radix passes, skipping digits that are constant across all keys including
padding. The final scatter leaves the sorted keys in shared memory for
run detection. The block checks the initial cell
against each coordinate bound. If any point needs a correction, HPZ retries
the chunk with the general encoder, which tracks original rows and handles
neighboring cells and lossless patches. Both paths use the same v1 layout.

The **K scheme** uses Hilbert-key multisets when the complete composite key
fits in 64 bits. Segments split at position run starts and at the boundaries of
particle superblocks of up to 1,024 rows. Each superblock stores three residual
slices for the first velocity of each segment and a gap slice for the remaining
velocities. Residuals predict the first velocity from the previous segment's
first velocity, starting at zero in each superblock. Gaps are differences
between consecutive Hilbert keys in a segment.

For chunked FAST K encoding with a 64-bit composite key and at most 30
Hilbert bits, the tile writes only the Hilbert key and a cell-start flag
in bit 31 to global memory. Both Golomb and Token remove that flag when
computing gaps. Wider Hilbert keys keep the original composite key.

The **L scheme** uses a truncated velocity key and Lorenzo residuals for wider
composite keys. In this scheme the encoder carries row indices through the
sort so it can gather the velocities in codec order. For eligible FAST
Golomb grids the encoder zero-extends the position field to 63 bits in
the v1 header. This leaves the highest Hilbert bit as the tie-breaker.
That bit is the high bit of the offset X velocity. Rows sharing both
the position cell and that bit retain input order. All three velocity
components still use their full quantized precision.

During sorting the encoder packs a 10- or 12-bit tile-local row number
below the significant key bits. Stable radix passes skip the row number.
A second kernel gathers each velocity axis, forms first differences and
packs the result. A warp of 32 differences of signed 16-bit values has
an exact 32-bit sum. Each slice has at most 17,408 bits, so its unary and
low-bit lengths fit into two independent 16-bit halves of a prefix sum.

The general Golomb writer also packs two 16-bit prefix sums for 32-bit
symbols. In a 1,024-symbol slice, each symbol contributes at most 32 low
bits and 49 unary bits. Zero contributions to a destination word require
no atomic update. Wider symbols keep the 64-bit scan.

## Entropy coding

The Golomb-family coder selects Rice, Exp-Golomb, or fixed-width coding
for groups of up to 32 values. On Ampere and newer GPUs, code selection uses
native warp reductions for 32-bit sums and maximum symbol width. The optional
Token mode also tries canonical Huffman coding on HIGH position streams and
K velocity gaps. The encoder compares Token against the planned Golomb
sizes, including selectors and word padding. When Token wins, the encoder
writes only the Token stream and skips copying Golomb metadata to the host.
Gap tables are conditioned on segment length. The decoder uses the file
metadata to select the representation for each stream.

The [joint device writer](../src/joint_archive.cuh) reserves bounded
slots for each 1,024-row slice. Two device prefix scans locate the final
streams. A small copy returns per-chunk totals and the retry flag.
The CPU serializes v1 headers and the directory. CUDA kernels compact
the slots into the final archive and compute each chunk's IEEE CRC32.
No row IDs or slot padding appear in the archive.

For the chunked host writer, FAST positions and Golomb-coded K slices
use GPU output buffers. The GPU writes the selectors,
size table and payload into one allocation per stream in file order. Up to
three leading bytes align the payload. A single download skips those bytes
and writes the stream directly into the archive.

For multi-stream FAST host input, the ordered writer finishes a chunk's
downloads before reusing its stream for another upload. Other slots can
continue encoding. The writer overlaps the previous checksum with the
next chunk and can initialize its output in the existing reserved space.
A larger payload falls back to the normal growing writer.

## HPZ v1 record layouts

### Sliced K records

Bit 0 at byte offset 19 in a chunk header identifies sliced K streams. Each of the
four velocity stream headers carries a trailing little-endian `u32` giving the
total number of code bytes. Each stream has `ceil(n / 1024)` superblocks, where
`n` is the chunk's particle count.
The decoder derives the code count of each slice from the position run-start
flags. A partial warp encodes only the values present, and the payload is
padded to a 32-bit word boundary. The position and L stream layouts retain
their original v1 encoding.

### FAST records

FAST sets mode byte 18 to 1 and stores the tile size at byte offset 20 in the
chunk header. The two position stream headers each carry a trailing
little-endian `u32` code-byte count. Each tile starts a position run superblock,
and an additional `u16` run count per superblock follows the particle totals.
Velocity slices use the same layout as HIGH.

### Token streams

In v1, chunk flag bit 1 at byte offset 19 enables a token stream mask at byte
offset 125. Bits 0, 1, and 5 select cell deltas, run counts, and velocity gaps.
A token stream stores 252 one-byte canonical code lengths per table in its
code region. Position streams use one table. Gap streams use nine tables,
indexed by the segment-length bit count capped at ten, minus two. Payload
symbols store the Huffman token followed by the remaining low bits, and each
slice ends at a 32-bit word boundary.

The reader also accepts packed K streams written by M2. The
[format implementation](../src/format.cpp) contains the complete serialization
and parsing logic.
