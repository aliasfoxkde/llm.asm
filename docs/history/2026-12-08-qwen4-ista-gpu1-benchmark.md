# P0.19f.4 — Qwen4 ISTA GPU1 repeated throughput baseline

**Captured:** 2026-12-08 21:04 UTC  
**Host:** Dell Precision T5500 at `192.168.0.203`  
**Result:** upstream llama.cpp completed two bounded benchmark runs with three repetitions each for the official ISTA Qwen4 IQ3_XXS model fully offloaded to GPU1. The follow-up used the normal 512-token prompt / 128-token generation workload and interval telemetry. This is a runtime reference baseline, not an `llm.asm` implementation or a fully isolated host benchmark.

## Configuration and identity

- Model: P0.19f-pinned `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` first shard (15,537,914,144 bytes, SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`) and its paired BF16 n-gram shard (40,960,917,696 bytes, SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`).
- Runtime: upstream llama.cpp `72a780e6a6b5e64aee96379f67765760003d7948`; `llama-bench` SHA-256 `dde7bb1394075cc07db042c5735c8ac8455d04f38f155891e617a748545ff6da`.
- Device: `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d` (physical GPU1, Tesla V100-SXM2-16GB). The process discovered exactly one CUDA device. `-ngl 99` requested all model layers; backend recorded as CUDA.
- Workload: primary run `-t 6 -p 64 -n 16 -b 128 -ub 64 -r 3`; follow-up `-t 6 -p 512 -n 128 -b 128 -ub 64 -r 3 -fa off -lm mmap`. Both were pinned to host CPUs 0–5 with `taskset`; `OMP_NUM_THREADS=6`. This build does not support `-c`; it used its build default context setting. No user-facing chat or adapter request was part of these measurements.
- GPU lock: `/home/mkinney/LLM/.gpu.lock` acquired exclusively for each complete command. `CUDA_VISIBLE_DEVICES` exposed only GPU1; GPU0 was hidden. The existing GPU0 `llama-server` retained 14,886 MiB throughout and was at 0% utilization in the before/after snapshots. GPU1 telemetry sampled once per second for 26 intervals on the longer run: peak 157 W, 54 °C, 84% SM utilization and 13,967 MiB framebuffer use. The configured/requested GPU1 power limit read 150 W before and after; after the run GPU1 returned to 0 MiB, 0% utilization and 25.46 W. `/usr/bin/time -v` reported 26.23 seconds elapsed, 50% CPU utilization normalized across the host, and 22,829,380 KiB maximum process RSS. Thus the existing GPU0 server remained resident, though it was compute-idle; the CPU and GPU1 were exercised by the benchmark.

NVIDIA documents `Instantaneous Power Draw` as the last measured board draw, and NVML states that GA100 and older architectures return instantaneous power. Volta V100 is in this older group; therefore the observed 157 W is a transient instantaneous sample, not a one-second average. The current/requested 150 W limit was unchanged. The maximum instantaneous sample coincided with a 100% `pviol` reading for that interval. NVIDIA describes the software power cap as reducing clocks when power demand is high; this indicates the cap was actively constraining performance during the sample, though it does not prove a physical hard instantaneous ceiling. Retain P0.7 physical qualification for the missing carrier/PSU/power-path evidence, but this bounded run does not prohibit further authorized GPU1 benchmarks under the existing limit. See [NVIDIA `nvidia-smi` power readings](https://docs.nvidia.com/deploy/nvidia-smi/#gpu-power-readings) and [NVML power query semantics](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html).

## Results

| Case | Mean throughput | Standard deviation | Repetitions |
|---|---:|---:|---:|
| Prompt evaluation, 64 tokens (preliminary short case) | 198.77 tokens/s | 15.26 tokens/s | 3 |
| Generation, 16 tokens (preliminary short case) | 26.48 tokens/s | 5.70 tokens/s | 3 |
| Prompt evaluation, 512 tokens (normal benchmark case) | 218.80 tokens/s | 11.33 tokens/s | 3 |
| Generation, 128 tokens (normal benchmark case) | 32.27 tokens/s | 3.48 tokens/s | 3 |

The normal-size generation spread is ~11% of the mean. Use the 512/128 case as the primary reference; the 64/16 measurement is preliminary and has greater relative variance. The 26 one-second GPU1 samples reached 13,967 MiB framebuffer use, 84% SM utilization, 54 °C and 157 W instantaneous power. After completion GPU1 returned to 0 MiB. The benchmark exited 0. RSS includes mmap-backed model pages and is not equivalent to resident physical RAM consumption.

Raw JSONL, binary hash, one-second `nvidia-smi dmon` telemetry, power query, before/after GPU and process snapshots, timestamps, and `/usr/bin/time -v` output are in [the evidence directory](evidence/2026-12-08-qwen4-gpu1-benchmark/). The initial command attempt failed immediately because this binary rejects `-c`; its captured error is preserved separately and no inference occurred during that failed attempt.

## Scope and next validation

This confirms an upstream Qwen4 GPU1 throughput baseline for both a short smoke workload and a normal llama-bench 512/128 case. It does not establish full-context memory capacity, adapter throughput, quality, a stable production rate, or Qwen4 support in `llm.asm`. **Inkling was not run on GPU0**; the GPU0-hosted server remains untouched. GPU1 was idle after the command. The instantaneous power readout above 150 W occurred while the power-cap violation metric showed active capping; do not treat the one-second dmon power field as a sustained average or proof the cap is disabled. Keep the configured limit unchanged, use only bounded single-GPU1 runs with the lock, and continue to defer stress/dual-GPU and GPU0 work until physical power-path qualification is complete.
