#!/usr/bin/env bash
# Run from the HPZ root. The external checkouts are read-only inputs.
set -euo pipefail
out=build/xyz
gpz=${GPZ_DIR:-../GPZ}
xny=${XNYGZIP_DIR:-../XnYGZip}
nvcc=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
cmake -S . -B "$out" -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build "$out" -j4 --target hpz

# Reuse the upstream chunk verifier with extra per-axis reductions, before
# the verifier's own main. Keep its lattice and exception checks intact.
python3 - "$xny/bench/verify.cu" "$out/check.cuh" <<'PY'
from pathlib import Path
import sys
source, main, _ = Path(sys.argv[1]).read_text().partition("int main(")
if not main or source.count("s += d * d;") != 1 or source.count("double sse") != 1:
    raise SystemExit("Expected XnYGZip verifier at 80fe1ac")
source = source.replace("double sse", "double axis_sse[3]{}, maximum[3]{}, sse")
source = source.replace("s += d * d;", """s += d * d;
    r.axis_sse[a] += d * d;
    r.maximum[a] = std::max(r.maximum[a], std::abs(d));""")
Path(sys.argv[2]).write_text(source)
PY

for unit in cudaWarpCompress utils CudaTimer; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 --maxrregcount=168 -I"$gpz/include" \
        -c "$gpz/src/$unit.cu" -o "$out/$unit.o"
done
libs=(-lz)
if grep -q HPZ_LIBDEFLATE_CRC32 "$out/CMakeFiles/hpz.dir/flags.make"; then
    libs+=(-ldeflate)
fi
"$nvcc" -O3 -std=c++20 -arch=sm_120 -Xcompiler -fopenmp --cudart shared \
    -Iinclude -I"$out" -I"$xny/bench" -I"$gpz/include" benchmarks/xyz/measure.cu \
    "$out"/{cudaWarpCompress,utils,CudaTimer}.o "$out/libhpz.a" "${libs[@]}" -o "$out/measure"
