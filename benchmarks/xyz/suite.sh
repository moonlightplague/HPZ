#!/usr/bin/env bash
# Run from the HPZ root after build.sh and the HM1 position export.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=16
out=build/xyz
measure_dataset() {
    local name=$1 input=$2 dir="$out/suite/$1"
    mkdir -p "$dir"
    for codec in HPZ-FAST XnYGZip GPZ; do
        echo "$name $codec"
        nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv
        "$out/measure" "$input" "$codec" | tee "$dir/$codec.jsonl"
        nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite \
            --force-overwrite=true --output="$dir/$codec" \
            "$out/measure" "$input" "$codec" --profile > "$dir/$codec.log" 2>&1
    done
}

measure_dataset HACC data/EXASKY-HACC-data-medium-size
measure_dataset HM1 "$out/HM1"
measure_dataset EXAALT data/SDRBENCH-EXAALT-2869440
python3 benchmarks/xyz/collect.py --suite
