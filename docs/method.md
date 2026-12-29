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

For those 4,096-row K tiles, 512 threads rank eight keys each in six-bit
radix passes. The rank and position stages share scratch space. A separate
kernel plans velocity slices from the sorted keys, so the sorter does not
need velocity scratch. If a value needs a lossless patch, the encoder
retries with the row-tracking sort and still plans the slices separately.

For 1,024-point positions-only tiles whose grid span and reciprocal steps
fit in float, a CUDA block ranks four Morton keys per thread in six-bit
radix passes. It writes the sorted keys directly to
the shared array used to find runs. The block checks the initial cell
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

The **L scheme** uses a truncated velocity key and Lorenzo residuals for wider
composite keys. In this scheme the encoder carries row indices through the
sort so it can gather the velocities in codec order.

## Entropy coding

The Golomb-family coder selects Rice, Exp-Golomb, or fixed-width coding
for groups of up to 32 values. On Ampere and newer GPUs, code selection uses
native warp reductions for 32-bit sums and maximum symbol width. The default
Token mode also tries canonical Huffman coding on HIGH position streams and
K velocity gaps. The encoder compares Token against the planned Golomb
sizes, including selectors and word padding. When Token wins, the encoder
writes only the Token stream and skips copying Golomb metadata to the host.
Gap tables are conditioned on segment length. The decoder uses the file
metadata to select the representation for each stream.

For FAST positions and Golomb-coded K slices, the GPU writes the selectors,
size table and payload into one allocation per stream in file order. Up to
three leading bytes align the payload. A single download skips those bytes
and writes the stream directly into the archive.

## HPZ v2 record layouts

The four magic bytes remain `HPZ\x01`. The little-endian version field at
offset 4 is now 2. After the 64-byte file header, each directory entry
contains a 64-bit absolute chunk offset, a 64-bit byte length and a 32-bit
particle count (20 bytes total). Chunk headers and encoded records are
unchanged. The first chunk starts at `64 + 20 * chunks`.

Readers also accept v1 directories with 24-byte entries, skipping the last
four bytes of each entry. Neither path computes CRC32. Length, layout,
range and entropy checks still run, but a bit flip that produces another
valid code can go undetected. Verification against original values checks
the error bound, not byte integrity. Use a separate integrity mechanism
when needed. V1 readers cannot read v2 archives.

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

In both versions, chunk flag bit 1 at byte offset 19 enables a token stream mask at byte
offset 125. Bits 0, 1, and 5 select cell deltas, run counts, and velocity gaps.
A token stream stores 252 one-byte canonical code lengths per table in its
code region. Position streams use one table. Gap streams use nine tables,
indexed by the segment-length bit count capped at ten, minus two. Payload
symbols store the Huffman token followed by the remaining low bits, and each
slice ends at a 32-bit word boundary.

The reader also accepts packed K streams written by M2. The
[format implementation](../src/format.cpp) contains the complete serialization
and parsing logic.
