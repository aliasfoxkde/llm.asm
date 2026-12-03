---
name: benchmarking
description: Use when measuring inference throughput, latency, quantization quality, memory usage, PCIe transfers, table caching, expert placement, or autotuning behavior.
---

# Benchmark execution

## Trigger
Use for every performance comparison or claim of a speed/quality/memory improvement.

## Prerequisites
Read [benchmark protocol](../../../docs/benchmarks/README.md), [engineering practices](../../../docs/PRACTICES.md), and the phase task's acceptance criteria. Confirm the target hardware baseline from P0.

## Procedure
1. Define the hypothesis and the exact metric before running.
2. Fix model, adapter, tokenizer, tensor formats, prompts, context, output length, sampling, concurrency and build.
3. Record source commit, binary hash, compiler flags, driver and hardware state.
4. Discover actual hardware and ensure the target path is supported.
5. Ensure the GPU is idle; use the host's configured exclusive lock where present.
6. Warm up using a declared policy; perform repeated, preferably interleaved A/B runs.
7. Capture raw results, median, spread, thermals, clocks, memory, transfers and errors.
8. Run quality/parity checks using the task's acceptance criteria.
9. Compare end-to-end performance against the best valid baseline, not just a favorable kernel.
10. Preserve failures, OOMs and negative results.
11. Update benchmark manifest and task evidence; only then mark acceptance complete.

## Required separation
Report CPU-only, each supported GPU, multi-GPU, and hybrid separately. Separate prefill/decode, per-session/aggregate tok/s, TTFT/tail latency, host RSS, VRAM, PCIe transfer, table cache and expert cache.

## Outputs
Machine-readable manifest, raw log, summarized report, quality result, and explicit go/no-go conclusion.

## Verification
Repeat any claimed win and confirm comparable inputs, output length, quality and thermal conditions. A single noisy run is not a performance result.

## Safety
Never start a heavy benchmark on an unverified T5500 dual-V100 configuration. Do not run overlapping GPU jobs unless contention is the explicit experiment. Do not change power limits or clocks without authorization.
