#!/usr/bin/env bash
set -euo pipefail
cd /tmp/p2-13i-2c770ee
GPU=GPU-027a17b6-6c89-5218-6011-b90f4980362d
TOKENS=151644,872,198,840,20772,3170,20579,14324,7269,6172,65192,44378,13,151645,198,151644,77091,198,151667,271,151668,271
(while :; do
    nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader
    sleep 0.1
done) >results/matched-telemetry.csv 2>results/matched-telemetry.stderr &
sampler=$!
cleanup() { kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; }
trap cleanup EXIT
for pair in 1 2 3; do
    case "$pair" in
        1) variants=(fp32 kv8 kv16) ;;
        2) variants=(kv16 fp32 kv8) ;;
        3) variants=(kv8 kv16 fp32) ;;
    esac
    for variant in "${variants[@]}"; do
        binary=build/asm-llm-gpu-volta
        if [[ "$variant" != fp32 ]]; then binary="build/asm-llm-gpu-volta-$variant"; fi
        env CUDA_VISIBLE_DEVICES="$GPU" /usr/bin/time \
            -f 'elapsed_s=%e cpu_pct=%P maxrss_kib=%M' \
            -o "results/matched-${variant}-${pair}.time" \
            "$binary" -m models/qwen3-0.6b-q8_0.asmbin \
            --tokens "$TOKENS" -n 8 -t 1 -c 256 --temp 0 --print-tokens \
            --dump-logits "results/matched-${variant}-${pair}-logits.bin" \
            >"results/matched-${variant}-${pair}.log" 2>&1
    done
done
cleanup
trap - EXIT
