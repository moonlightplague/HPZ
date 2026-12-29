#!/usr/bin/env bash
# Run from the HPZ root after build.sh and the HM1 position export.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=16
out=${XYZ_BUILD_DIR:-build/xyz}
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

# With no arguments retain the original full-suite report and plot inputs.
if (( $# == 0 )); then
    datasets=(HACC HM1 EXAALT)
else
    datasets=("$@")
fi
for name in "${datasets[@]}"; do
    case "$name" in
        HACC) measure_dataset HACC "${HACC_DIR:-data/EXASKY-HACC-data-medium-size}" ;;
        HM1) measure_dataset HM1 "${HM1_DIR:-$out/HM1}" ;;
        EXAALT) measure_dataset EXAALT "${EXAALT_DIR:-data/SDRBENCH-EXAALT-2869440}" ;;
        *) echo "Unknown dataset: $name" >&2; exit 1 ;;
    esac
done
if (( $# == 0 )); then
    python3 benchmarks/xyz/collect.py --suite
else
    python3 benchmarks/xyz/collect.py --datasets "$@" | tee "$out/throughput.md"
fi
