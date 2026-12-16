# P0.19f.9 — Validate the MTP-patched ISTA Qwen4 checkpoint on GPU1

**Date:** 2026-12-16 19:37 UTC
**Branch:** `stable`
**Host:** T5500 (192.168.0.203)

## Summary

The MTP-patched ISTA Qwen4 IQ3_XXS checkpoint loaded successfully on UUID-pinned V100 GPU1 and returned the expected arithmetic answer `42` with normal stop. This validates that the 30 MTP tensor replacements applied by the Hub's patch script produce a functional checkpoint compatible with the upstream llama.cpp runtime.

## Model and Patch

- **Base model:** ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF IQ3_XXS at revision `59927ab1c064e8e822557d052bc92023ec7e26c3`
- **First shard SHA-256:** `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` (matches Hub)
- **MTP patch:** `mtp-patch-20261207.bin` (486,792,192 bytes) applied 30 MTP tensor replacements
- **Patch verification:** Both the original checkpoint and patch payload passed SHA-256 checks before patching

## Runtime Configuration

- **Runtime:** upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948`
- **Binary SHA-256:** `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`
- **Inference threads:** 6
- **Context:** 512
- **Batch/microbatch:** 128/128
- **Slots:** 1
- **GPU layers requested:** 99 (all)
- **Temperature:** 0
- **Seed:** 42

## GPU Telemetry

- **Visible device:** GPU-027a17b6-6c89-5218-6011-b90f4980362d (V100 GPU1)
- **Configured power limit:** 150 W
- **Peak framebuffer:** 13,961 MiB
- **Peak SM utilization:** 55%
- **Peak temperature:** 49°C (GPU), 46°C (memory)
- **Peak instantaneous power:** 60 W
- **Power/thermal violations:** 0
- **GPU0 unchanged:** 14,889 MiB, 0% utilization throughout
- **GPU1 returned to idle:** 0 MiB after server shutdown

## Request and Response

- **Endpoint:** `/v1/chat/completions`
- **Prompt:** "What is 19 + 23? Answer with just the number." (38 tokens)
- **Completion:** "42" (25 tokens)
- **Finish reason:** stop
- **Response ID:** `chatcmpl-S7sUejl4TaYX3L1TF62Xkd4ml2rjXvG8`
- **Prompt throughput:** 23.40 tok/s
- **Decode throughput:** 17.63 tok/s

## Isolation and Cleanup

- GPU1 lock held at `/run/user/1000/t5500-gpu1.lock`
- GPU0 pre-existing server allocation unchanged (14,889 MiB, 0%)
- GPU1 returned to 0 MiB after server shutdown
- Lock released

## Evidence

- [Manifest](evidence/2026-12-16-qwen4-ista-mtp-refresh/manifest.json)
- [Response JSON](evidence/2026-12-16-qwen4-ista-mtp-refresh/response.json)
- [GPU before/after snapshots](evidence/2026-12-16-qwen4-ista-mtp-refresh/gpu-before.txt)
- [GPU telemetry (dmon)](evidence/2026-12-16-qwen4-ista-mtp-refresh/dmon.txt)
- [Server log tail](evidence/2026-12-16-qwen4-ista-mtp-refresh/server-log-tail.txt)

## Conclusion

**Met for functional validation.** The MTP-patched checkpoint loads and produces correct output on GPU1 under the upstream runtime. This is a functional refresh, not a benchmark baseline or `llm.asm` support claim. The patch script's SHA-256 verification ensures the checkpoint integrity before and after patching.
