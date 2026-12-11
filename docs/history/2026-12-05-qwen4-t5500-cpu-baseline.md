# Qwen4 T5500 CPU reference baseline

**Task:** P0.19c
**Captured:** 2026-12-06 01:34:45 UTC
**Status:** complete for an upstream CPU-only reference; not an `llm.asm` baseline.

## Setup

The target was the T5500 with one Intel Xeon X5675 socket (6 physical cores, 12 logical CPUs), one NUMA node and 94 GiB reported memory. The run used six llama.cpp inference threads, pinned to logical CPUs 0–5, one logical CPU per physical core; siblings are 6–11. CPU temperature and frequency were not sampled during the run.

The model was Qwen4-35B-A3B Unsloth UD-Q3_K_XL, cached revision `85a51187d937d87d799be9a10fa30732ee31432c`. Both active GGUF shard byte counts and SHA-256 values are pinned in the [machine-readable manifest](evidence/2026-12-05-qwen4-t5500-cpu-baseline.json). The upstream engine source was `/home/mkinney/repos/llama-qwen4-test`, clean `master` at `72a780e6a6b5e64aee96379f67765760003d7948`; binary SHA-256 and build flags are in the manifest. The CUDA-enabled binary was forced CPU-only with `CUDA_VISIBLE_DEVICES=-1` and `-ngl 0`.

The exact command is preserved in the manifest. It measured three repetitions of prefill with 64 prompt tokens and decode with 16 generated tokens (`-t 6 -b 512 -ub 128 -fa off -lm mmap`). Default llama-bench warmup remained enabled. The command did not expose a separately pinned context size. The preceding full model SHA scans likely warmed the OS page cache, so this is a warm-cache result, not a cold-load measurement. No adapter or draft model was passed; sidecar auto-loading was not verified.

## Results

| Lane | Samples (tokens/s) | Mean | Sample SD | Median |
|---|---|---:|---:|---:|
| Prefill, 64 tokens | 3.83801, 3.81574, 3.83689 | 3.830214 | 0.012549 | 3.83689 |
| Decode, 16 tokens | 2.44716, 2.42275, 2.45782 | 2.442576 | 0.017979 | 2.44716 |

The process ran for 89.01 seconds, used 520.35 user and 1.53 system CPU seconds, peaked at 19,561,940 KiB RSS, incurred 22 major page faults, and reported no swap-outs. `pidstat` recorded a steady six-thread mean of 595.24% CPU (approximately one full logical CPU per pinned thread); `/usr/bin/time` reported 586% average CPU. The small difference is expected from sampling windows and process accounting.

Both V100s stayed at 0% SM and memory utilization in 178 monitor samples. Post-run, both had 0 MiB used, at 41/40 C and 26.38/25.46 W. See the [P0.7b passive refresh](evidence/2026-12-05-t5500-p0-7b-idle-refresh.txt). This confirms no observed GPU activity during the CPU run; it does not clear the physical safety gate.

## Evidence and limits

- Raw benchmark JSON, stdout log, pidstat, `/usr/bin/time -v`, and GPU monitor samples are retained alongside the manifest in `history/evidence/`.
- The run validates that this upstream llama.cpp build can execute a short Qwen4 CPU workload on the X5675. It does not validate `llm.asm` Qwen4 or Inkling execution, GPU throughput, quality, context scaling, thermal stability under sustained load, or superiority over another model.
- P0.7 remains blocked on physical PSU/carrier/power-routing/cooling evidence. No V100 workload was attempted. The next Qwen4 baseline step is a GPU comparison only after P0.7 passes and sidecar/generation configuration is pinned.
