# P2.9 — Volta host route and Qwen3 model baseline

**Date:** 2026-12-08  
**Status:** bounded single-V100 Qwen3 model execution passed; throughput remains provisional while the CPU pilot shares physical cores.  
**Scope:** validate the newly isolated `sm_70` production host route on T5500 GPU1 without changing GPU0 or the normal CC8 build.

The tested binary and PTX hashes are tied to implementation commit [`2759723`](https://github.com/aliasfoxkde/llm.asm/commit/2759723), its Git tree OID, and the commit patch SHA-256 in the manifest. The working tree was dirty during the build; the exact implementation changes are preserved in that commit.

## Changes

- Added a deterministic PTX module builder for 23 audited CC7-safe entries. It emits `.version 6.0`, `.target sm_70`, the ternary matvec launch-geometry global, and rejects Tensor Core, PDL, Ampere asynchronous-copy, and barrier instructions.
- Added `make gpu-volta`, a separate `SAFE_CPU=1 -DGPU_VOLTA -DNO_TC_ATTN -DNO_MMA3` build. It selects the Volta image and maps host slots that are compiled out to safe compatible entries. The ordinary GPU build keeps its sm_80 image and CC8 guard.
- Fixed both GPU object lists to include CPU feature dispatch, safe scalar math, and tensor metadata, which current `main.asm` / `transformer.asm` require.
- The X5675 has no AVX. The first execution audit found AVX VEX scalar instructions in GPU host control math and `compute_rope_cs`; the Volta build now uses SSE2 scalar operations and `compute_rope_cs_safe`. The final binary loaded and ran on the actual X5675.

## Validation and baseline

- `make test-volta-ptx-extraction`: five extractor tests and three module-builder tests passed.
- The combined Volta PTX JIT-loaded on physical GPU1 and all 23 unique host exports resolved.
- A pinned official Qwen3-0.6B Q8_0 model was exported to `.asmbin` v2 from Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`; model SHA-256 is `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`.
- Same-machine CPU/GPU validation used the identical 22 prompt token IDs, context 256, and 151,936 logits. CPU and GPU had cosine `1.0000000000`, max absolute delta `3.0040741e-05`, RMSE `6.0033513e-06`, identical top-1 token `70293`, and KL(CPU‖GPU) `1.8569484e-12`.
- Five repeated GPU1 runs at context 256, 22 prompt tokens, eight greedy output tokens, one host inference thread, and `CUDA_VISIBLE_DEVICES=1` measured:

  | Metric | Median | Range |
  |---|---:|---:|
  | Prefill | 568.40 tok/s | 546.94–569.49 tok/s |
  | Decode | 483.78 tok/s | 464.01–484.69 tok/s |

- A separate run also completed at the normal 2048 context setting: 507.02 tok/s prefill and 456.63 tok/s decode for this same short prompt/output. This is a smoke result, not a repeated 2048-context baseline.
- T5500 CPU reference: SAFE_CPU, one inference thread, 22 prompt tokens, one generated token, context 256. It measured 0.80 tok/s prefill and 99% process CPU. CPU6 shares physical core 0 with the active pilot’s CPU0, so this timing is contaminated and is retained only as execution metadata; logits remain valid for parity.
- GPU1 was V100-SXM2-16GB, CC7.0, PCI `0000:04:00.0`, driver 580.196.07. Across the sampled run telemetry GPU1 peaked at 983 MiB VRAM, 65% utilization, 138.7 W, and 48°C; configured power limit was 150 W. GPU0 stayed at 14,855 MiB and 0% utilization. GPU1 returned to 0 MiB/0% after each run.

## Limits and follow-up

This establishes a bounded experimental Qwen3 Q8_0 Volta route only. It does not establish Qwen4 or Inkling support, ternary model end-to-end parity, long-context quality, KV8/KV16 compatibility, throughput at concurrency, multi-GPU execution, or sustained thermal/power safety. The CPU pilot pins CPUs 0–5, while those are SMT siblings of CPUs 6–11; therefore the observed GPU throughput is provisional and should be rerun after P0.19b ends. The earlier T5500 source fixture had no NASM; the binary was assembled locally and linked on T5500 with its CUDA driver library.

P0.7 physical/power evidence still gates sustained and dual-GPU work. RTX runtime remains gated by P0.10. The T5500 Qwen4 request is still unsupported by this Qwen3-specific loader.

Raw logs, telemetry, both logits arrays, and the machine-readable manifest are in [P2.9 evidence](evidence/2026-12-08-p2-9-volta-model/). The validated support boundary is summarized in the [GPU capability matrix](../knowledge/gpu-kernel-capability.md).
