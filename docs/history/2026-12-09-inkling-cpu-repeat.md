# Inkling IQ3_S repeated T5500 CPU reference

**Captured:** 2026-12-09 00:22:50–00:28:35 UTC
**Task:** P0.19f.6
**Host:** T5500 at `192.168.0.203`
**Result:** three CPU-only requests completed through upstream llama.cpp with CUDA visibility empty and GPU layers set to zero. The GPU0 hosted server remained in place and neither V100 was used.

## Setup and measurements

The official ISTA IQ3_S file matched SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`. Upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948` ran with six inference threads, context 512, batch 128, microbatch 64, one slot, `-ngl 0`, and `CUDA_VISIBLE_DEVICES` empty. One warmup request completed before the three measured requests. The test prompt was the same as the GPU1 reference; server prompt caching was disabled so all measured prompt tokens were processed.

| Request | Prompt tokens | Completion tokens | Prefill tok/s | Decode tok/s | HTTP seconds |
|---|---:|---:|---:|---:|---:|
| 1 | 28 | 51 | 1.326 | 1.173 | 63.782 |
| 2 | 28 | 51 | 1.328 | 1.144 | 64.802 |
| 3 | 28 | 51 | 1.317 | 1.148 | 64.810 |

All requests returned answer `2` with normal stop. Median prefill was **1.326 tok/s** (1.317–1.328); median decode was **1.148 tok/s** (1.144–1.173). The server process samples had a 587% median and 592% maximum CPU utilization, equivalent to roughly six logical CPUs; peak RSS was 11.35 GiB. Affinity was not pinned. This confirms CPU use but is not an `llm.asm` performance result.

For context, the separately captured GPU1 request series measured 56.20 tok/s median decode with one host thread. That is about 48.9× the six-thread CPU decode rate for these short upstream requests. The output lengths differ by one token; GPU1 used prompt KV reuse on two requests and has only one uncached prefill sample. This ratio is descriptive, not a controlled speedup claim.

## GPU and process isolation

Before, during and after the CPU run, both V100s sampled 0% utilization and 0 MiB on GPU1; GPU0's hosted `llama-server` PID 1164 retained 14,889 MiB and sampled 0%. The CPU process reported no CUDA-capable device and used zero GPU layers. After cleanup, the lock was free and GPU1 remained at 0 MiB / 0%; the GPU0 allocation was unchanged.

The three requests and server shutdown succeeded, but the outer SSH wrapper returned status 1: under `set -e`, its `wait` on the deliberately terminated telemetry sampler propagated the sampler's nonzero signal status. The failed wrapper exit is preserved in [the diagnosis](evidence/2026-12-09-inkling-cpu-repeat/wrapper-exit-diagnosis.txt); it does not indicate an inference-request failure.

This is a short upstream CPU reference, not Inkling support in `llm.asm`, a broad quality result, or GPU0 evidence. GPU0 remains occupied, and P0.7 physical/power qualification remains open. See the [machine manifest and raw evidence](evidence/2026-12-09-inkling-cpu-repeat/manifest.json).
