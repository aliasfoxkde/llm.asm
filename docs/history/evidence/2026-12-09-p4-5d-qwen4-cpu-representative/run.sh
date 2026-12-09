#!/usr/bin/env bash
set -euo pipefail

ROOT=/tmp/p4-5d-qwen4-cpu
BIN=/home/mkinney/repos/llama-qwen4-test/build/bin/llama-bench
MODEL=/data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf

mkdir -p "$ROOT"
cd "$ROOT"
printf 'captured=%s\n' "$(date -u +%FT%TZ)" > host-before.txt
uname -a >> host-before.txt
lscpu >> host-before.txt
free -h >> host-before.txt
pidstat -u -p 1164 1 3 > hosted-server-cpu.txt 2>&1 || true
"$BIN" --version > runtime-version.txt 2>&1
sha256sum "$BIN" > runtime-sha256.txt
stat -c '%s bytes; mtime=%y; path=%n' "$MODEL" > model-stat.txt
printf '%s  %s (pinned SHA-256 from P0.19f artifact validation)\n' \
    187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d "$MODEL" > model-sha256.txt
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader > gpu-before.csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader > processes-before.csv
flock -n /home/mkinney/LLM/.gpu.lock -c true

for threads in 1 2 4 6 12; do
    printf 'threads=%s\n' "$threads" > "t${threads}.meta"
    started=$(date +%s%N)
    timeout 900 taskset -c 0-11 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$threads" \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$BIN" -m "$MODEL" -p 64 -n 16 -r 3 -t "$threads" -ngl 0 \
        -b 512 -ub 128 -ctk f16 -ctv f16 -o jsonl \
        > "t${threads}.jsonl" 2> "t${threads}.stderr" &
    benchmark_pid=$!
    worker_pid=
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        worker_pid=$(pgrep -P "$benchmark_pid" | head -n 1 || true)
        test -n "$worker_pid" && break
        sleep 0.1
    done
    test -n "$worker_pid"
    pidstat -u -r -d -p "$worker_pid" 1 > "t${threads}.pidstat" 2>&1 &
    monitor_pid=$!
    set +e
    wait "$benchmark_pid"
    status=$?
    set -e
    ended=$(date +%s%N)
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    printf 'exit_status=%s\nstart_ns=%s\nend_ns=%s\nelapsed_seconds=%.6f\n' \
        "$status" "$started" "$ended" \
        "$(awk -v s="$started" -v e="$ended" 'BEGIN { print (e-s)/1000000000 }')" \
        >> "t${threads}.meta"
    printf 'timeout_pid=%s\nworker_pid=%s\n' "$benchmark_pid" "$worker_pid" >> "t${threads}.meta"
    test "$status" -eq 0
done

nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader > gpu-after.csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader > processes-after.csv
printf 'captured=%s\n' "$(date -u +%FT%TZ)" > host-after.txt
uptime >> host-after.txt
free -h >> host-after.txt
