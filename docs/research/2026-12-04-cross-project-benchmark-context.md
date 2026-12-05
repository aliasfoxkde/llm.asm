# Cross-project llama.cpp benchmark context

**Date recorded:** 2026-12-04  
**Status:** user-reported external benchmark context; manifests pending  
**Scope:** a separate llama.cpp fork/project and benchmark session, not llm.asm.

## Project separation

The user maintains two distinct efforts:
1. aliasfoxkde/llm.asm, the inference-engine fork and evolving research roadmap documented in this repository.
2. A separate llama.cpp fork/project, where local T5500 and Modal burst-compute experiments have been run.

These results are useful context for hardware planning, but they do not establish llm.asm performance or feature support.

## Reported measurements

| Platform | Configuration | Reported result |
|---|---|---:|
| Dell Precision T5500, 2× Tesla V100 16GB | Local llama.cpp, aggregate | ~200 tok/s |
| Modal, single H100 | c8 aggregate concurrency | >1,050 tok/s |
| Modal, single H200 | c8 aggregate concurrency | ~1,340 tok/s |
| Modal, RTX PRO 6000 | Same reported comparison | Lower throughput than H100/H200 |
| Modal H100/H200 | Prefill | ~29k; exact definition/unit not yet recorded |

All figures are transcribed from the user's report, not independently reproduced in this repository. Cloud throughput is aggregate across eight concurrent sessions, not per-session decode speed. Do not compare it directly with a single-stream result.

## Fedora RTX 5060 Ti hypothesis

The user expects the Fedora workstation's single RTX 5060 Ti 16GB to potentially approach the T5500's roughly 200 tok/s aggregate result from two V100 16GB GPUs.

This is plausible enough to test, but not safe to assume:
- RTX 5060 Ti is a newer single GPU with 16GB VRAM.
- The T5500 has two V100 cards and 32GB aggregate VRAM, but usable capacity and throughput depend on whether the workload is replicated or sharded and on inter-GPU topology/overhead.
- Aggregate theoretical bandwidth is not equivalent to end-to-end decode throughput.
- Model fit, quantization, attention/KV implementation, batch size, concurrency, context, sampling, kernel quality, PCIe transfers, power and thermals can dominate.
- A 16GB single-GPU run with all weights resident is a different execution regime from a two-GPU split if the latter requires model sharding.

Treat the Fedora-vs-T5500 comparison as a benchmark hypothesis, not a forecast or baseline.

## Required comparison manifest

For both local systems, record:
- Exact model/checkpoint and tokenizer hashes.
- Quantization and all model/KV/attention formats.
- llama.cpp repository, commit, build flags, compiler and CUDA/toolkit version.
- GPU model, VBIOS/driver, clocks/power limits, PCIe topology and GPU split/offload settings.
- Context length, prompt length, generated tokens, sampling parameters and stop conditions.
- Number of concurrent sessions, per-session settings, request arrival pattern and queue policy.
- Warm-up, repetitions, measurement interval and whether throughput is aggregate generated tokens divided by wall-clock time.
- Prefill definition and units (prompt tokens/sec, total batch throughput, or another metric).
- Per-session decode, aggregate decode, TTFT, p50/p95 completion latency, prefill, peak/steady VRAM/RAM and output quality.
- Power draw and thermal state after sustained operation.

For Modal, also record exact instance type, GPU allocation, container image, CPU/RAM allocation, storage/model load time, region and provider-side utilization where relevant.

## How to use this information in llm.asm

- Keep these numbers in this explicitly external-context note and a clearly labelled section of knowledge/baselines.md.
- Do not copy them into llm.asm feature claims, release notes or project performance marketing.
- Use them to define a reproducible workload matrix for the user's own hardware.
- When llm.asm is benchmarked, use its own commit, binary and raw run artifacts; compare against llama.cpp only within a matched experiment.
- A separate llama.cpp project/session should own its own benchmark ledger and implementation plan.

## Next validation

Capture the existing llama.cpp run manifests from the separate project when convenient. Then run a controlled Fedora RTX 5060 Ti vs T5500 dual-V100 comparison using the same llama.cpp revision, model, quantization, context, concurrency and measurement procedure. Independently benchmark llm.asm after its P0 baseline gate; do not conflate the two engines.
