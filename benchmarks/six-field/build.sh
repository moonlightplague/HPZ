#!/usr/bin/env bash
# Run from the HPZ root. The external checkouts are read-only inputs.
set -euo pipefail
out=${XYZ_BUILD_DIR:-build/six-field}
arch=${CUDA_ARCH:-120}
gpz=${GPZ_DIR:-research/GPZ}
xny=${XNYGZIP_DIR:-research/XnYGZip}
nvcc=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
cmake -S . -B "$out" -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build "$out" -j4 --target hpz

here=benchmarks/six-field
patch --batch --fuzz=0 -o "$out/xnygzip.cu" "$xny/xnygzip.cu" < "$here/xny-order.patch"
patch --batch --fuzz=0 -o "$out/cudaWarpCompress.cu" "$gpz/src/cudaWarpCompress.cu" < "$here/gpz-order.patch"
patch --batch --fuzz=0 "$out/cudaWarpCompress.cu" < benchmarks/position-only/xyz/gpz-decoder.patch
"$nvcc" -O3 -std=c++17 -arch="sm_$arch" --maxrregcount=168 -I"$gpz/include" \
    -c "$out/cudaWarpCompress.cu" -o "$out/cudaWarpCompress.o"
for unit in utils CudaTimer; do
    "$nvcc" -O3 -std=c++17 -arch="sm_$arch" --maxrregcount=168 -I"$gpz/include" \
        -c "$gpz/src/$unit.cu" -o "$out/$unit.o"
done
libs=(-lz)
crc_lib=$(cat "$out/hpz-crc-libs.txt")
if [[ -n "$crc_lib" ]]; then
    libs+=("$crc_lib")
fi
"$nvcc" -O3 -std=c++20 -arch="sm_$arch" -Xcompiler -fopenmp --cudart shared \
    -Iinclude -I"$out" -I"$gpz/include" "$here/measure.cu" \
    "$out"/{cudaWarpCompress,utils,CudaTimer}.o "$out/libhpz.a" "${libs[@]}" -o "$out/measure"
