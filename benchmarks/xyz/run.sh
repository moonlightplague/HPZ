#!/usr/bin/env bash
# Run after build.sh. Set CUDA_VISIBLE_DEVICES to select a single GPU.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=16
data=${1:-data/EXASKY-HACC-data-medium-size}
out=build/xyz
codecs=(XnYGZip GPZ HPZ)
if [[ $# == 2 && ${2:-} == --fast ]]; then
    codecs=(XnYGZip HPZ HPZ-FAST)
elif [[ $# -gt 1 ]]; then
    echo "Usage: $0 [DATASET [--fast]]" >&2
    exit 1
fi
for codec in "${codecs[@]}"; do
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv
    "$out/measure" "$data" "$codec" | tee "$out/$codec.jsonl"
done
for codec in "${codecs[@]}"; do
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite \
        --force-overwrite=true --output="$out/$codec" \
        "$out/measure" "$data" "$codec" --profile > "$out/$codec.log" 2>&1
done
python3 benchmarks/xyz/collect.py "${@:2}"
