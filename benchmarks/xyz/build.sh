#!/usr/bin/env bash
# Run from the HPZ root. The external checkouts are read-only inputs.
set -euo pipefail
out=${XYZ_BUILD_DIR:-build/xyz}
arch=${CUDA_ARCH:-120}
gpz=${GPZ_DIR:-../GPZ}
xny=${XNYGZIP_DIR:-../XnYGZip}
nvcc=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
cmake -S . -B "$out" -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build "$out" -j4 --target hpz

# Reuse the upstream chunk verifier with original-order reconstruction, before
# the verifier's own main. Keep its lattice and exception checks intact.
python3 - "$xny/bench/verify.cu" "$out/check.cuh" <<'PY'
from pathlib import Path
import sys
source, main, _ = Path(sys.argv[1]).read_text().partition("int main(")
# The verifier already matches lossless and exception rows exactly. Seed the
# output with these and replace only reconstructed lattice coordinates.
edits = {
    "float qs, float ds, double eps) {": "float qs, float ds, double eps, float (*matched)[3]) {",
    "ChunkResult r;": """ChunkResult r;
    for (int l = 0; l < nv; ++l) {
        matched[l][0] = X[b0 + l]; matched[l][1] = Y[b0 + l]; matched[l][2] = Z[b0 + l];
    }""",
    "s += d * d;": "s += d * d; matched[l][a] = std::fma((float)q[a], ds, og[a]);",
}
for old, new in edits.items():
    if not main or source.count(old) != 1:
        raise SystemExit("Expected XnYGZip verifier at 80fe1ac")
    source = source.replace(old, new)
Path(sys.argv[2]).write_text(source)
PY

# Correct the 3-D decoder's prefix-sum bounds in a build-local copy.
patch --batch --fuzz=0 -o "$out/cudaWarpCompress.cu" "$gpz/src/cudaWarpCompress.cu" \
    < benchmarks/xyz/gpz-decoder.patch
"$nvcc" -O3 -std=c++17 -arch="sm_$arch" --maxrregcount=168 -I"$gpz/include" \
    -c "$out/cudaWarpCompress.cu" -o "$out/cudaWarpCompress.o"
for unit in utils CudaTimer; do
    "$nvcc" -O3 -std=c++17 -arch="sm_$arch" --maxrregcount=168 -I"$gpz/include" \
        -c "$gpz/src/$unit.cu" -o "$out/$unit.o"
done
libs=(-lz)
crc_lib=""
if [[ -f "$out/hpz-crc-libs.txt" ]]; then
    crc_lib=$(cat "$out/hpz-crc-libs.txt")
elif grep -q HPZ_LIBDEFLATE_CRC32 "$out/CMakeFiles/hpz.dir/flags.make"; then
    crc_lib=-ldeflate
fi
if [[ -n "$crc_lib" ]]; then
    libs+=("$crc_lib")
fi
"$nvcc" -O3 -std=c++20 -arch="sm_$arch" -Xcompiler -fopenmp --cudart shared \
    -Iinclude -I"$out" -I"$xny/bench" -I"$gpz/include" benchmarks/xyz/measure.cu \
    "$out"/{cudaWarpCompress,utils,CudaTimer}.o "$out/libhpz.a" "${libs[@]}" -o "$out/measure"
