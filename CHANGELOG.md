# Changelog

## Unreleased

- Implement positions-only HIGH compression and decompression with CUDA, strict
  position bounds, checksummed HPZ v1 files, and random-access chunk decoding.
- Add the C++ API, command-line tool, and GPU regression tests.
- Record HACC prefix hashes and document the build, CLI, and validation.
- Add six-field HIGH compression using Hilbert velocity multisets and the
  Lorenzo fallback, with lossless exception patches and order-aware verification.
- Record six-field HACC golden streams and the full-snapshot verification results.
