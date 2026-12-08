# P0.19f.4 — Qwen4 ISTA GPU1 repeated throughput baseline

**Captured:** 2026-12-08 21:04 UTC  
**Host:** Dell Precision T5500 at `192.168.0.203`  
**Result:** upstream llama.cpp completed three repetitions for each prompt-evaluation and generation case with the official ISTA Qwen4 IQ3_XXS model fully offloaded to GPU1. This is a runtime reference baseline, not an `llm.asm` implementation or a fully isolated host benchmark.

## Configuration and identity

- Model: P0.19f-pinned `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` first shard (15,537,914,144 bytes, SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`) and its paired BF16 n-gram shard (40,960,917,696 bytes, SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`).
- Runtime: upstream llama.cpp `72a780e6a6b5e64aee96379f67765760003d7948`; `llama-bench` SHA-256 `dde7bb1394075cc07db042c5735c8ac8455d04f38f155891e617a748545ff6da`.
- Device: `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d` (physical GPU1, Tesla V100-SXM2-16GB). The process discovered exactly one CUDA device. `-ngl 99` requested all model layers; backend recorded as CUDA.
- Workload: `-t 6 -p 64 -n 16 -b 128 -ub 64 -r 3 -fa off -lm mmap`, pinned to host CPUs 0–5 with `taskset`; `OMP_NUM_THREADS=6`. This build does not support `-c`; the benchmark ran with its build default context setting. No user-facing chat or adapter request was part of this measurement.
- GPU lock: `/home/mkinney/LLM/.gpu.lock` acquired exclusively for the complete command. GPU0 was not visible to the benchmark. The existing GPU0 `llama-server` retained 14,886 MiB throughout; before/after snapshots showed GPU0 at 0% utilization, 44.94 W, 51 °C and GPU1 after-run at 0 MiB, 100% utilization sample, 61.63 W, 47 °C. Both configured limits were 150 W. These are snapshots rather than sampled peaks, and the resident GPU0 service means the host was not fully isolated.

## Results

| Case | Mean throughput | Standard deviation | Repetitions |
|---|---:|---:|---:|
| Prompt evaluation, 64 tokens | 198.77 tokens/s | 15.26 tokens/s | 3 |
| Generation, 16 tokens | 26.48 tokens/s | 5.70 tokens/s | 3 |

The generation spread is substantial (~22% of the mean), so treat these figures as a first repeated reference and rerun after controlling competing host activity before using small differences to rank optimizations. Peak GPU memory was not captured; the post-run query showed GPU1 at 0 MiB, consistent with the benchmark having exited and released its allocation. `/usr/bin/time -v` reported 15,559,652 KiB maximum process RSS, 9 seconds elapsed and exit status 0. RSS includes mmap-backed model pages and is not equivalent to resident physical RAM consumption.

Raw JSONL, binary hash, before/after GPU and process snapshots, timestamps, and `/usr/bin/time -v` output are in [the evidence directory](evidence/2026-12-08-qwen4-gpu1-benchmark/). The initial command attempt failed immediately because this binary rejects `-c`; its captured error is preserved separately and no inference occurred during that failed attempt.

## Scope and next validation

This confirms an upstream Qwen4 GPU1 throughput baseline for a tiny synthetic workload. It does not establish full-context memory capacity, adapter throughput, quality, a stable production rate, or Qwen4 support in `llm.asm`. **Inkling was not run on GPU0**; the GPU0-hosted server remains untouched. GPU1 was free after the command. Before comparing kernel changes, collect a quiet-host repeated baseline with interval telemetry and workload-specific sequence lengths; keep GPU0 hidden and preserve the shared GPU lock.
