# Inkling IQ3_S bounded T5500 GPU1 smoke

**Captured:** 2026-12-08 UTC  
**Host:** T5500 at 192.168.0.203  
**Result:** one upstream llama.cpp full GPU1-offload request passed. Inkling was not run on GPU0; GPU0 belonged to the user's hosted server and remained hidden from the test process.

## Setup and result

The local IQ3_S file matched the pinned official ISTA artifact hash (8a351537…62aa4cb, 11,425,259,648 bytes). Upstream llama.cpp commit 72a780e6a6b5e64aee96379f67765760003d7948 loaded all model layers onto V100 GPU1 UUID GPU-027a17b6-6c89-5218-6011-b90f4980362d. The run held /home/mkinney/LLM/.gpu.lock, exposed only that UUID, used one inference thread, context 512, batch 128, microbatch 64, F16 KV, and one slot. The prompt “What is 1 + 1? Reply with one digit.” returned “2” with finish_reason=stop.

| Measurement | GPU1 result |
|---|---:|
| Prompt / completion | 28 / 48 tokens |
| Prompt / decode rate | 46.67 / 50.01 tokens/s |
| Server request time | 1.540 s |
| Peak VRAM | 10,541 MiB |
| Peak sampled utilization | 77% |
| Peak temperature | 50 °C |
| Peak sampled power | 139.74 W (configured limit 150 W) |
| Post-cleanup allocation | 0 MiB |

These are one-request smoke timings, not an isolated baseline. The model generated 48 tokens of internal reasoning to return a one-digit answer. The 11.4 GB model passed a complete weight load while occupying about 10.5 GiB of GPU memory.

## GPU0 and safety observation

GPU0 was already running the hosted llama-server and retained 14,889 MiB throughout the captured run. It was not exposed to our process or modified. Telemetry sampled GPU0 between 71–99% utilization and up to 81 °C; one sample reported 178.88 W against its configured 150 W limit. That measurement is associated with the pre-existing GPU0 workload, not attributed to the GPU1 request. It reinforces the existing unresolved power-limit discrepancy, so no further GPU work should run until the observation is reconciled. GPU1 itself peaked below its configured limit and returned to 0 MiB after shutdown.

This report does not establish Inkling inference on GPU0, an llm.asm model route, long-context operation, adapter support, model quality, or repeatable throughput. The full machine-readable manifest and raw request/response/server/telemetry files are in [evidence](evidence/2026-12-08-inkling-gpu1-smoke/).
