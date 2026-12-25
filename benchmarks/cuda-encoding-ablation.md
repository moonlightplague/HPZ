# CUDA encoding ablation

The reference uses the encoder from local C10 commit `c506abd` and the
compression pool policy from `gpu-optimize` commit `59587b4`. All-off builds
the new code with the three changes disabled. The production build enables
all three changes.

- **H** uses five shift-XOR steps in forward Hilbert encoding.
- **D** batches device-to-host metadata copies separately for positions and
  sliced velocities. The explicit waits go from three to one for positions,
  and from six or eight to one for sliced velocities. Transfers still target
  pageable host buffers.
- **G** packs Token Gap values and contexts using the existing prefix count
  of velocity segments. FAST Token preflight allocates one entry per actual
  gap. The high-mode and decode layouts continue to use fixed slice starts.

Measurements use the RTX 3060 Laptop under WSL, CUDA 12.8.93, and
`-O3 -arch=sm_86`. Inputs contain six fields, are resident in GPU memory
and use FAST Token, relative bounds of 0.001, tile 4096 and one stream.
The adaptive pool thresholds are 32 MiB for the clustered synthetic input,
128 MiB for the sparse synthetic input and the two 8,388,608-row HACC
windows, and 512 MiB for the 33,554,432-row HACC window.
The order of the six
processes is reference, loop, XOR, XOR, loop, reference. Each process
runs four rotating cases per round, with five warmup and ten timed rounds.
The table gives medians from 20 samples per configuration. Transfer of the
original input, file I/O and strict validation are outside the timed scope.

Throughput changes below are relative to all-off. The reference column
shows the measured latency of the original code under the same pool policy.

| Input | Reference ms | All-off ms | H | D | G | H+D | H+G | D+G | H+D+G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HACC first 8,388,608 | 35.31 | 34.95 | +0.1% | -0.5% | -2.3% | +0.4% | -2.3% | -0.3% | -1.2% |
| HACC last 8,388,608 | 26.73 | 26.43 | -0.3% | -0.2% | -0.3% | +0.7% | -1.3% | +0.0% | +0.6% |
| HACC first 33,554,432 | 132.61 | 133.81 | +0.9% | +0.8% | +0.6% | +0.7% | +0.6% | +0.0% | +0.5% |
| Clustered synthetic, 1,048,593 | 5.77 | 5.64 | -4.6% | -0.8% | -0.3% | -4.9% | -4.4% | -1.3% | -3.2% |
| Sparse synthetic, 4,194,304 | 36.57 | 34.96 | -2.1% | -1.5% | -0.3% | -3.3% | -2.7% | -0.4% | -2.3% |

| Input | Gap arrays before MiB | Gap arrays after MiB | Pool peak used before MiB | Pool peak used after MiB |
|---|---:|---:|---:|---:|
| HACC first 8,388,608 | 40.000 | 21.925 | 118.039 | 108.971 |
| HACC last 8,388,608 | 40.000 | 32.130 | 116.578 | 108.708 |
| HACC first 33,554,432 | 160.000 | 106.398 | 469.703 | 430.768 |
| Clustered synthetic, 1,048,593 | 5.000 | 4.922 | 16.032 | 15.954 |
| Sparse synthetic, 4,194,304 | 20.000 | 325 bytes | 61.098 | 61.098 |

The 33,554,432-row HACC workload used 38.9 MiB less pool memory at
its peak with packed Gap staging, a reduction of 8.3%. All three changes
together took 133.11 ms on that workload. The original implementation
took 132.61 ms and the all-off implementation took 133.81 ms. The
measured throughput changes for the individual candidates vary with the
input and lie within about one percent on the default-size HACC chunk.

The pool peak excludes input buffers allocated outside the pool. Every
candidate archive matched the original encoder byte for byte and passed
strict verification for all six fields. The project CUDA tests and the
Hilbert mask equivalence check for input widths 1 through 21 also passed.
The experiment covers a single real dataset and two synthetic distributions.
