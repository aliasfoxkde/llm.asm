# Qwen4 T5500 GPU1 reference baseline

**Task:** P0.19d
**Captured:** 2026-12-06 03:32–03:42 UTC
**Status:** benchmark and one-request smoke completed on upstream llama.cpp; not an `llm.asm` GPU result.

## Setup and isolation

The target was physical GPU1 at PCI bus `00000000:04:00.0`, a Tesla V100-SXM2-16GB (CC 7.0, 16,144 MiB, driver 580.196.07). `CUDA_VISIBLE_DEVICES=1` exposed only this GPU to each engine process; its process-local CUDA index was therefore 0. GPU0 was not made visible. Each run acquired the exclusive T5500 lock at `~/LLM/.gpu.lock` and found no compute process on GPU1.

The model, two shard hashes, upstream build, binary hash, and compiler settings match the [P0.19c CPU manifest](evidence/2026-12-05-qwen4-t5500-cpu-baseline.json). The engine was upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948`, built with CUDA enabled. The run pinned six inference threads to logical CPUs 0–5 (one per physical core), with batch 512, ubatch 128, F16 KV, flash attention off, mmap loading, and default warmups. It used a warm model/page cache. Context size was not separately pinned by `llama-bench`.

This is mixed CPU/GPU layer offload, not GPU-only inference: 8–32 of 40 model layers were offloaded to GPU1. No PLE, MTP, adapter, or other sidecar was passed. This uses llama.cpp as a reference benchmark only; it does not add an external library dependency to `llm.asm` or change the project CUDA code.

## Repeated benchmark results

| GPU layers | 64-token prefill mean ± sample SD | 16-token decode mean ± sample SD | Max sampled GPU memory | Max sampled power | Max GPU temp |
|---:|---:|---:|---:|---:|---:|
| CPU only | 3.830 ± 0.013 tok/s | 2.443 ± 0.018 tok/s | — | — | — |
| 8 | 38.040 ± 2.132 tok/s | 3.077 ± 0.035 tok/s | 3,893 MiB | 66 W | 48 °C |
| 16 | 50.537 ± 3.002 tok/s | 3.868 ± 0.034 tok/s | 7,597 MiB | 69 W | 50 °C |
| 24 | 67.364 ± 3.977 tok/s | 5.132 ± 0.110 tok/s | 10,989 MiB | 66 W | 52 °C |
| 30 | 90.880 ± 5.439 tok/s | 7.320 ± 0.250 tok/s | 13,459 MiB | 139 W | 54 °C |
| 32 | 97.632 ± 4.928 tok/s | 8.536 ± 0.224 tok/s | 14,281 MiB | **188 W** | 49 °C |

Each GPU configuration has three measured repetitions per lane. The full sample values and telemetry summaries are in the [machine-readable manifest](evidence/2026-12-06-qwen4-t5500-v100-gpu1-baseline.json), with raw `llama-bench`, `/usr/bin/time -v`, and `nvidia-smi dmon` files alongside it. The CPU-only reference is separately documented in the [CPU report](2026-12-05-qwen4-t5500-cpu-baseline.md).

The 32-layer setting was fastest among the tested settings, but its memory peak left about 1.8 GiB free and one instantaneous `dmon` power reading reached 188 W. The reported current/requested power limit was 150 W before and after the run. The V100 NVML interface reports instantaneous power, and NVIDIA describes the limit as a threshold that triggers the power-management algorithm. The run therefore does not confirm that the configured limit is a hard ceiling. At 30 layers the maximum sampled power was 139 W, but the `dmon` power-limit-throttle field reached 100% in one sample. I have not labeled either profile a production optimum. See the [read-only power-limit recheck](evidence/2026-12-06-t5500-p0-7c-power-cap-recheck.txt) and [NVIDIA NVML power API](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html).

## Model smoke and current state

An upstream `llama-server` run with 30 layers on GPU1 completed a deterministic chat request: “What is 1 + 1? Reply with one digit.” With temperature 0 and 64 output tokens allowed, it returned `2`, stopped normally after 31 completion tokens, and logged 7.27 decode tok/s. A first attempt capped at 16 tokens ended during reasoning (`finish_reason=length`); it is retained and was retried with a sufficient output cap. This validates a basic response path only, not general model quality.

GPU1 returned to 0 MiB and 0% utilization after cleanup. A later passive sample showed about 25.46 W and 41 °C. GPU0 was not used. During the 30-layer run, the process averaged 311% CPU; during the 32-layer run it averaged 290%. The six threads were pinned to CPUs 0–5. Per-thread GPU-run utilization and CPU temperature/frequency were not separately recorded.

## Boundaries and next work

- This proves the pinned upstream engine can run short Qwen4 prefill/decode and a basic request on V100 CC7.0 with partial layer offload. It does not prove `llm.asm` supports Qwen4 or V100. The project CUDA module still targets CC8.0+.
- Qwen4 quality, long-context behavior, sidecar pairing, MTP, sustained thermal behavior, PLE, and matched model comparison remain untested.
- The user stated that the system is adequately cooled and authorized GPU1 use under the 150 W setting. The observed 188 W instantaneous sample conflicts with the claim that the setting cannot be exceeded; keep the power behavior unresolved. Do not extend load testing or select a production profile until the reading is explained.
- The installed PSU and carrier/power wiring still have no independently captured part numbers. The user’s cooling assurance is recorded as user-provided, not as a physical inspection.
- Future kernels should be implemented as a small in-tree backend informed by CUTLASS/llama.cpp/Tinygrad patterns. No direct dependency on those external runtimes is planned.
