# Validation and benchmarks

Run these commands from the repository root.

## Build tests

Use CTest to run the GPU tests after [building HPZ](../README.md#installation).

```sh
ctest --test-dir build --output-on-failure
```

## HACC regression checks

Run the following against the SDRBench HACC medium snapshot to check the v1
chunk and stream hashes for the first 1 million and 4 million particles.
Position-only and L streams match the prototype, and the sliced K streams have
their own fixtures.

```sh
python3 tests/hacc_golden.py build/hpz path/to/EXASKY-HACC-data-medium-size --six-fields
```

## XYZ benchmarks

The [benchmark suite](../benchmarks/README.md) compares HPZ FAST, XnYGZip
and GPZ on HACC, HM1 and EXAALT. It reports compression ratio, bitrate,
PSNR and per-axis errors, plus host-to-host and active kernel rates in both
directions. GPU compression timing starts after the range scan and ends
when the entire archive is ready for download. See the
[device API example](usage.md#device-input-and-device-archive).
