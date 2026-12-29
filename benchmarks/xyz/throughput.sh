#!/usr/bin/env bash
# Build and compare HPZ FAST, XnYGZip and GPZ on the same XYZ columns.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: bash benchmarks/xyz/throughput.sh [--device] [HACC] [HM1] [EXAALT]
Default dataset is HACC. Use GPZ_DIR, XNYGZIP_DIR, HACC_DIR, HM1_DIR or
EXAALT_DIR for alternate checkouts or input directories. Paths are relative
to the HPZ root. Select one GPU with CUDA_VISIBLE_DEVICES (default 0).
NVCC defaults to /usr/local/cuda-12.8/bin/nvcc and CUDA_ARCH to 120.
Outputs go to XYZ_BUILD_DIR (default build/fast-throughput).
Use --device to time compression after the XYZ range scan through complete
GPU packaging, including scaling, CPU time and intermediate transfers.
The device run defaults to build/device-throughput and needs no nsys.
HELP
    exit 0
fi
device=0
tools=(cmake python3 patch nvidia-smi)
if [[ ${1:-} == --device ]]; then
    device=1
    shift
    export XYZ_BUILD_DIR=${XYZ_BUILD_DIR:-build/device-throughput}
else
    tools+=(nsys)
fi
if (( $# == 0 )); then set -- HACC; fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export XYZ_BUILD_DIR=${XYZ_BUILD_DIR:-build/fast-throughput}
export GPZ_DIR=${GPZ_DIR:-../GPZ} XNYGZIP_DIR=${XNYGZIP_DIR:-../XnYGZip}
export HM1_DIR=${HM1_DIR:-build/xyz/HM1}
export NVCC=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
for tool in "${tools[@]}" "$NVCC"; do
    command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }
done
for file in "$GPZ_DIR/src/cudaWarpCompress.cu" "$XNYGZIP_DIR/bench/verify.cu"; do
    [[ -r $file ]] || { echo "Missing source: $file" >&2; exit 1; }
done
for dataset in "$@"; do
    case "$dataset" in
        HACC) input=${HACC_DIR:-data/EXASKY-HACC-data-medium-size} ;;
        EXAALT) input=${EXAALT_DIR:-data/SDRBENCH-EXAALT-2869440} ;;
        HM1)
            input=$HM1_DIR
            if [[ ! -e $input ]]; then
                mkdir -p "$(dirname "$input")"
                python3 benchmarks/hypermillennium.py data/new_data/snapshot_7/cfg_7.0 "$input" \
                    --box-int 2131203619 --positions-only
            fi ;;
        *) echo "Unknown dataset: $dataset. Use --help for options." >&2; exit 1 ;;
    esac
    for axis in xx yy zz; do
        [[ -s $input/$axis.f32 ]] || { echo "Missing input: $input/$axis.f32" >&2; exit 1; }
    done
done
bash benchmarks/xyz/build.sh
{
    date -u
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES CUDA_ARCH=${CUDA_ARCH:-120}"
    nvidia-smi --query-gpu=index,name,driver_version --format=csv
    "$NVCC" --version
    if (( !device )); then nsys --version; fi
    for repo in . "$XNYGZIP_DIR" "$GPZ_DIR"; do
        echo "$repo $(git -C "$repo" rev-parse HEAD 2>/dev/null || echo unknown)"
    done
} | tee "$XYZ_BUILD_DIR/environment.txt"
if (( device )); then
    OMP_NUM_THREADS=16 python3 -B benchmarks/xyz/device_suite.py "$@"
    echo "Results in $XYZ_BUILD_DIR/device.{md,csv,json}"
else
    bash benchmarks/xyz/suite.sh "$@"
    echo "Results in $XYZ_BUILD_DIR/throughput.{md,csv,json}"
fi
