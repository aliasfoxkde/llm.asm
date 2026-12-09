# P4.5d — Representative ISTA Qwen4 CPU sweep on T5500

## Result

The pinned ISTA-DASLab Qwen4 IQ3_XXS model was benchmarked through upstream llama.cpp with 64 prompt tokens and 16 generated tokens, three measured repetitions at each setting. Six threads led at **2.520 prefill / 1.986 decode tok/s**. Twelve threads was slower at 2.458 / 1.928 tok/s.

| Threads | Prefill tok/s | Decode tok/s | Sampled process CPU peak | Sampled RSS peak | Wall seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.454 | 0.364 | 101% | 19.45 GiB | 701.197 |
| 2 | 0.906 | 0.777 | 201% | 19.45 GiB | 347.530 |
| 4 | 1.751 | 1.455 | 401% | 19.45 GiB | 181.786 |
| 6 | **2.520** | **1.986** | 601% | 19.44 GiB | 128.026 |
| 12 | 2.458 | 1.928 | 1203% | 19.45 GiB | 131.358 |

The six-thread result closely reproduces the previous P0.19f six-thread 64/16 baseline (2.516 / 1.992 tok/s). `llama-bench` creates synthetic vocabulary-token prompts with `std::rand`; there is no `srand` call in the pinned benchmark source, and each thread arm ran in a fresh process, so candidates began from the same default token stream. This is a throughput workload, not natural-language quality coverage. The benchmark source defaults to one prompt warmup and one generation warmup before each set of three measured repetitions; source revision and hash are captured. CPU affinity allowed logical CPUs 0–11; `llama-bench` used the requested thread count. CPU/RSS peaks are one-second process samples.

## Identity and isolation

- Host: T5500, Xeon X5675, six physical / twelve logical CPUs, Ubuntu 24.04.5.
- Runtime: upstream llama.cpp `1.1.0-dev`, full source commit `72a780e6a6b5e64aee96379f67765760003d7948`; binary SHA-256 `dde7bb1394075cc07db042c5735c8ac8455d04f38f155891e617a748545ff6da`.
- Model: ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, 15,537,914,144-byte first shard, previously pinned SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`. The second shard symlink resolved to the 40,960,917,696-byte BF16 n-gram file, previously pinned SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`. The 40.96 GB shard was not rehashed during this run.
- Workload: `-p 64 -n 16 -r 3 -ngl 0`, batch 512, microbatch 128, F16 KV, `CUDA_VISIBLE_DEVICES` empty. The CUDA-enabled upstream binary logged that it found no CUDA-capable device and proceeded with zero GPU layers.
- GPU0 stayed at 14,889 MiB / 0% before and after, with hosted `llama-server` PID 1164 unchanged. A short preflight `pidstat` sample showed that process at 0% CPU. GPU1 stayed at 0 MiB / 0%. No GPU backend was exercised and the shared lock was available before the run.
- All five settings exited 0 below their 900-second per-arm timeout. Host available RAM was 82 GiB before and after. The post-run load average reflects the just-completed CPU sweep, including the twelve-thread arm.

This is an upstream CPU throughput reference, not `llm.asm` Qwen4 support, a quality test, or a GPU result. CPU package temperature, effective clock and power were not sampled during the run: unprivileged `turbostat` could not open the MSR device. No throttling or thermal conclusion is made. Existing feature/support documentation continues to mark native Qwen4 inference unsupported.

**Evidence:** [raw benchmark, source and host captures](evidence/2026-12-09-p4-5d-qwen4-cpu-representative/), [machine-readable manifest](evidence/2026-12-09-p4-5d-qwen4-cpu-representative/manifest.json), [verifier](../../scripts/verify_qwen4_cpu_representative_sweep.py), and [prior P0.19f baseline](2026-12-07-qwen4-ista-pi-baseline.md).
