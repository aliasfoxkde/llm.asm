# Inkling IQ3_S repeated T5500 GPU1 reference

**Captured:** 2026-12-09 00:12:05–00:12:57 UTC
**Task:** P0.19f.5
**Host:** T5500 at `192.168.0.203`
**Result:** three upstream llama.cpp requests completed on UUID-pinned GPU1. The hosted GPU0 server was left untouched. Inkling was not run on GPU0, and this is not an `llm.asm` result.

## Setup and measurements

The official ISTA IQ3_S file matched SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`. The T5500 ran upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948`, binary SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`. All model layers were assigned to physical GPU1, with one inference thread, context 512, batch 128, microbatch 64, one slot and the exclusive `/home/mkinney/LLM/.gpu.lock`. `CUDA_VISIBLE_DEVICES` contained only GPU1's UUID.

Each request used the same 28-token arithmetic prompt, temperature 0, seed 42 and 64-token cap. All three returned answer `2`, 52 completion tokens and normal stop. Decode results were:

| Request | Decode tok/s | Prompt cache hit | HTTP seconds |
|---|---:|---:|---:|
| 1 | 55.54 | 0 tokens | 1.417 |
| 2 | 56.20 | 24 tokens | 1.020 |
| 3 | 56.50 | 24 tokens | 0.994 |

Median decode throughput was **56.20 tok/s** (range **55.54–56.50**). The one uncached prefill measured 56.92 tok/s. Requests 2 and 3 reused 24 prompt tokens from the server KV cache, so their prefill rates are not comparable; no repeated prefill baseline is claimed. Server process samples were 95.0–95.3% CPU, consistent with one host thread.

One-second GPU1 sampling recorded 10,529 MiB peak framebuffer use, 95% peak utilization, 53°C and 149.98 W, with the configured limit at 150 W. Two seconds after shutdown GPU1 returned to 0 MiB / 0%, 25.94 W and 41°C; the lock was free. The 149.98 W sample is close to the configured limit and does not rule out shorter unsampled peaks.

## Isolation and limits

GPU0's pre-existing `llama-server` PID 1164 retained 14,889 MiB before, during and after. GPU0 was not exposed to the test process or modified; no Inkling GPU0 metrics exist. The fresh observation is recorded in [the post-settle host snapshot](evidence/2026-12-09-inkling-gpu1-repeat/post-settle-host-snapshot.txt).

This is a short **upstream reference** and does not establish an Inkling `llm.asm` path, GPU0 execution, sustained operation, quality, or model support. P0.7 physical/power qualification remains open. Full telemetry, responses, commands' resulting logs and hashes are in [the machine manifest and raw evidence](evidence/2026-12-09-inkling-gpu1-repeat/manifest.json).
