#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 GPU_BINARY MODEL OUTPUT_DIR" >&2
  exit 2
fi

gpu_binary=$(realpath "$1")
model=$(realpath "$2")
output_dir=$(realpath -m "$3")
gpu_uuid=GPU-027a17b6-6c89-5218-6011-b90f4980362d
gpu_lock=/home/mkinney/LLM/.gpu.lock
prompt='Output only one Python line defining square(n) to return n times n.'

[[ -x "$gpu_binary" ]] || { echo "GPU binary is not executable: $gpu_binary" >&2; exit 2; }
[[ -r "$model" ]] || { echo "Model is not readable: $model" >&2; exit 2; }
command -v nvidia-smi >/dev/null
command -v taskset >/dev/null
command -v flock >/dev/null

mkdir -p "$output_dir"
exec 9>"$gpu_lock"
flock -n 9 || { echo "GPU lock is busy: $gpu_lock" >&2; exit 3; }

export CUDA_VISIBLE_DEVICES="$gpu_uuid"
nvidia-smi -i "$gpu_uuid" --query-gpu=uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/gpu-before.csv"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/all-gpus-before.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader >"$output_dir/compute-apps-before.csv"
used_mib=$(cut -d, -f2 "$output_dir/gpu-before.csv" | tr -d ' MiB')
if (( used_mib > 512 )); then
  echo "GPU1 is not idle ($used_mib MiB in use); refusing benchmark" >&2
  exit 4
fi

nvidia-smi dmon -i "$gpu_uuid" -d 1 -o DT >"$output_dir/gpu-dmon.csv" 2>&1 &
dmon_pid=$!
cleanup() {
  kill "$dmon_pid" 2>/dev/null || true
  wait "$dmon_pid" 2>/dev/null || true
}
trap cleanup EXIT

run_one() {
  local label=$1
  /usr/bin/time -v -o "$output_dir/$label.time" \
    taskset -c 6-11 env OMP_NUM_THREADS=1 "$gpu_binary" \
      -m "$model" -t 1 -c 512 -n 32 --temp 0 --seed 42 -p "$prompt" \
      >"$output_dir/$label.stdout" 2>"$output_dir/$label.stderr"
}

run_pair() {
  local mode=$1
  local index=$2
  local start end elapsed
  start=$(date +%s%N)
  if [[ "$mode" == serial ]]; then
    run_one "$mode-$index-a"
    run_one "$mode-$index-b"
  else
    run_one "$mode-$index-a" & local pid_a=$!
    run_one "$mode-$index-b" & local pid_b=$!
    wait "$pid_a"
    wait "$pid_b"
  fi
  end=$(date +%s%N)
  elapsed=$(awk -v a="$start" -v b="$end" 'BEGIN { printf "%.6f", (b-a)/1000000000 }')
  printf '%s,%s,%s\n' "$mode" "$index" "$elapsed" >>"$output_dir/pair-times.csv"
}

printf 'mode,repetition,pair_wall_seconds\n' >"$output_dir/pair-times.csv"
for repetition in 1 2 3; do
  run_pair serial "$repetition"
  run_pair concurrent "$repetition"
done

sleep 2
nvidia-smi -i "$gpu_uuid" --query-gpu=uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/gpu-after.csv"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/all-gpus-after.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader >"$output_dir/compute-apps-after.csv"
