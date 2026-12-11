#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "usage: $0 CPU_BINARY GPU_BINARY MODEL PROMPT_FILE OUTPUT_DIR" >&2
  exit 2
fi

cpu_binary=$(realpath "$1")
gpu_binary=$(realpath "$2")
model=$(realpath "$3")
prompt_file=$(realpath "$4")
output_dir=$(realpath -m "$5")
gpu_uuid=GPU-027a17b6-6c89-5218-6011-b90f4980362d
gpu_lock=/home/mkinney/LLM/.gpu.lock
prompt=$(cat "$prompt_file")

[[ -x "$cpu_binary" && -x "$gpu_binary" ]] || { echo "runtime binary is not executable" >&2; exit 2; }
[[ -r "$model" && -r "$prompt_file" ]] || { echo "model or prompt is not readable" >&2; exit 2; }
command -v nvidia-smi >/dev/null
command -v taskset >/dev/null
command -v flock >/dev/null

mkdir -p "$output_dir"
exec 9>"$gpu_lock"
flock -n 9 || { echo "GPU lock is busy: $gpu_lock" >&2; exit 3; }
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/all-gpus-before.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader >"$output_dir/compute-apps-before.csv"
nvidia-smi -i "$gpu_uuid" --query-gpu=uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/gpu-before.csv"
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
  local backend=$1
  local repetition=$2
  local binary environment_threads
  if [[ "$backend" == cpu ]]; then
    binary=$cpu_binary
    environment_threads=5
    /usr/bin/time -v -o "$output_dir/$backend-$repetition.time" \
      taskset -c 6-11 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$environment_threads" \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$binary" -m "$model" \
        -t 5 -c 1024 -n 16 --temp 0 --seed 42 -p "$prompt" \
        >"$output_dir/$backend-$repetition.stdout" 2>"$output_dir/$backend-$repetition.stderr"
  else
    binary=$gpu_binary
    environment_threads=1
    /usr/bin/time -v -o "$output_dir/$backend-$repetition.time" \
      taskset -c 6-11 env CUDA_VISIBLE_DEVICES="$gpu_uuid" OMP_NUM_THREADS="$environment_threads" \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$binary" -m "$model" \
        -t 1 -c 1024 -n 16 --temp 0 --seed 42 -p "$prompt" \
        >"$output_dir/$backend-$repetition.stdout" 2>"$output_dir/$backend-$repetition.stderr"
  fi
}

for repetition in 1 2 3; do
  run_one cpu "$repetition"
  run_one gpu1 "$repetition"
done

sleep 2
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/all-gpus-after.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader >"$output_dir/compute-apps-after.csv"
nvidia-smi -i "$gpu_uuid" --query-gpu=uuid,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu --format=csv,noheader >"$output_dir/gpu-after.csv"
