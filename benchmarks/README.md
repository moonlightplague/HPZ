# Particle compression benchmarks

Both suites use the full HACC, HyperMillennium HM1 and EXAALT snapshots.
They compare HPZ FAST with XnYGZip and GPZ at four per-field relative
error targets from `1e-2` through `1e-5`.

| Input | Results | Method and reproduction |
| --- | --- | --- |
| XYZ positions | [Position-only summary](position-only/SUMMARY.md) | [XYZ guide](position-only/README.md) |
| XYZ positions and velocities | [Six-field summary](six-field/SUMMARY.md) | [Six-field adapters and guide](six-field/README.md) |

Run either suite from the repository root after setting up the dependencies
and data described in its guide.

```sh
CUDA_VISIBLE_DEVICES=1 python3 -B benchmarks/run.py
CUDA_VISIBLE_DEVICES=1 python3 -B benchmarks/run.py --six-field
```

The default build directories are `build/benchmark` and `build/six-field`.
Generated files stay outside the published results.
