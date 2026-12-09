# P0.19f.8 — Current ISTA Qwen4 GPU1 smoke refresh

**Captured:** 2026-12-09 05:32 UTC on T5500 (`192.168.0.203`). **Result:** the staged ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS checkpoint loaded through upstream llama.cpp on UUID-pinned V100 GPU1 and returned the correct arithmetic answer with normal stop. This is a short functional refresh, not a benchmark or `llm.asm` support claim.

## Run

- The first shell wrapper failed before starting model inference; its detached read-only `nvidia-smi dmon` sampler inherited the host lock. The sampler was identified by its exact output path, stopped, and preserved as `wrapper-failure-dmon.txt`. A corrected wrapper installed cleanup traps before starting child processes and acquired `/home/mkinney/LLM/.gpu.lock` successfully.
- Model: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, IQ3_XXS revision `59927ab1c064e8e822557d052bc92023ec7e26c3`. The first shard path and 15,537,914,144-byte size were rechecked. The linked BF16 n-gram sidecar resolved to its expected file. SHA-256 values remain those independently verified in [P0.19f.7](2026-12-09-qwen4-ista-gpu1-chat-smoke.md); this refresh did not rehash the 56.5 GB artifact pair.
- Runtime: upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948`, binary SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`.
- Requested all model layers on GPU1 (`-ngl 99`), one slot, context 512, batch/microbatch 128, six inference threads, temperature 0, seed 42. `CUDA_VISIBLE_DEVICES` contained only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`.
- The OpenAI-compatible endpoint returned HTTP 200 and `42` to “What is 19 plus 23? Reply with only the number.” with `finish_reason=stop`. This one short request measured 3.23 prompt tok/s and 35.62 decode tok/s; these values are not a stable baseline because this was one cold request and the long n-gram sidecar was paged in.

## Resource observation and scope

GPU1 peaked at 13,961 MiB, 85% SM, 46°C GPU / 42°C memory and 60 W instantaneous draw against the configured 150 W limit. `pviol` and `tviol` were zero in the captured samples. After shutdown it returned to 0 MiB and settled to 0% utilization; an immediate query briefly showed stale 100% utilization with zero framebuffer use. GPU0's pre-existing server remained at 14,889 MiB, 0% utilization and about 44.46 W throughout; the test could not see GPU0. The lock was released. No stress or dual-GPU workload ran.

The upstream server logged ignored `blk.40.*` tensors, as in earlier reference runs. Pi-Agent LoRA, MTP, vision and long-context behavior were not enabled. Qwen4 graph loading, model semantics and kernel integration remain absent from `llm.asm`; this confirms only that the requested artifact runs through the installed reference runtime on GPU1.

## Evidence

- [Machine-readable run manifest and evidence index](evidence/2026-12-09-qwen4-ista-gpu1-current-refresh/)
- [Combined raw server log, HTTP response, process snapshot and GPU telemetry](evidence/2026-12-09-qwen4-ista-gpu1-current-refresh/raw/remote-artifacts.txt)
- [Remote command output and before/after resource snapshots](evidence/2026-12-09-qwen4-ista-gpu1-current-refresh/remote-run.txt)
- [Independent post-cleanup process/lock check](evidence/2026-12-09-qwen4-ista-gpu1-current-refresh/post-cleanup-check.txt)
- [Previous repeated chat and decode baseline](2026-12-09-qwen4-ista-gpu1-chat-smoke.md), [llama-bench baseline](2026-12-08-qwen4-ista-gpu1-benchmark.md), and [model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
