# NVIDIA, Intel oneDNN and Tinygrad implementation audit

**Date:** 2026-12-05  
**Status:** source-based research; no imported code, kernel changes, GPU execution, or support claims.  
**Task:** P1.158  
**Repositories examined:** NVIDIA TensorRT-LLM and CUTLASS, Intel oneDNN, and tinygrad. Primary documentation and upstream repository pages were consulted on the date above. Rolling `main` documentation is linked as such; it is not a source revision pin.

## Executive assessment

The useful common lesson is to make optimization evidence observable and constrain the search space before timing. These projects do not supply a drop-in Inkling implementation: TensorRT-LLM and CUTLASS target NVIDIA GPUs; oneDNN exposes a broad primitive/JIT stack rather than this repository's packed GGUF assembly runtime; tinygrad's graph compiler and BEAM search operate at a different abstraction level. Their patterns can inform `llm.asm`'s experiment design, dispatch diagnostics, and candidate management without importing their code.

The best near-term transfer is a reproducible CPU dispatch and kernel benchmark protocol that reports the selected path alongside latency, with correctness validated against existing scalar references. Do not begin a GPU kernel search: RTX load and V100 safety/access prerequisites still fail. Do not add a general autotuner until a deterministic workload manifest, candidate bounds, correctness checks, and persistence key are specified.

## Source audit

### NVIDIA: TensorRT-LLM quantization

TensorRT-LLM describes quantization as a recipe and model-support matrix, and its current docs limit some default PyTorch backend FP4/FP8 support to Hopper and Blackwell. The matrix is model- and format-specific. Quantized runs consume quantization metadata from pre-quantized checkpoints; benchmark setup also records the quantization configuration. See [quantization documentation](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/quantization.md) and [benchmarking documentation](https://nvidia.github.io/TensorRT-LLM/performance/perf-benchmarking.html).

**Transfer:** maintain an explicit tuple of model, tensor format, activation/cache format, backend, and hardware support. A format name alone is not evidence that a model/runtime pair is supported. Benchmark manifests should record quantization provenance and configuration, not only a label such as “4-bit”.

**Not transferable as-is:** FP8/FP4 recipes and checkpoint metadata do not establish support for GGUF IQ3_S, the Inkling adapter, the RTX 5060 Ti, or Volta. TensorRT-LLM backend support is not a substitute for `llm.asm` correctness or model quality gates.

### NVIDIA: CUTLASS profiling and candidate search

CUTLASS Profiler can enumerate, verify, and profile generated operation instances. Its docs describe layered instantiation controls and warn that exhaustive modern-GPU kernel instantiation can create millions of combinations, take hours, and include untested configurations. The profiler also has explicit warmup, iteration, duration, and verification controls. See [CUTLASS Profiler](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html).

**Transfer:** tune in stages. Start from a small architecture-valid candidate set; compile/verify it; then benchmark with fixed warmup and iteration policy. Bound search by shape and device, reject candidates that fail correctness, and record compilation time separately from steady-state execution. This supports a future measured CPU/GPU dispatch table better than an unbounded sweep.

**Not transferable as-is:** CTA clusters, MMA shapes, CUDA graphs, and CUTLASS operation instances are CUDA/GPU concepts. CUTLASS profiler output cannot establish the best CPU Q4 kernel or satisfy the currently blocked V100/RTX safety gates.

### Intel: oneDNN CPU dispatch and observability

oneDNN says it detects CPU ISA at runtime and uses JIT implementations. Its dispatcher controls can cap detected ISA (for example, to compare an AVX2 implementation on an AVX-512-capable machine). The `ONEDNN_VERBOSE` output can report CPU ISA, primitive implementation/dispatch decisions, cache events, primitive creation, and execution times; the docs warn that verbose profiling adds overhead. See [CPU dispatcher controls](https://uxlfoundation.github.io/oneDNN/dev_guide_cpu_dispatcher_control.html) and [verbose mode](https://uxlfoundation.github.io/oneDNN/dev_guide_verbose.html).

oneDNN's primitive cache reuses JIT-created primitives with identical parameters and has a bounded LRU capacity. See [primitive cache](https://uxlfoundation.github.io/oneDNN/v3.0/dev_guide_primitive_cache.html).

**Transfer:** expose a diagnostic mode that reports detected CPU capabilities and the actual dispatch chosen for each measured kernel. Keep a baseline-safe implementation and test feature caps on newer hardware to validate fallback correctness. Split cold setup/JIT cost from steady-state inference, and track allocation/cache effects separately from token throughput.

**Not transferable as-is:** `ONEDNN_MAX_CPU_ISA` changes oneDNN dispatch only; it does not mask CPU features in `llm.asm`. oneDNN's primitive cache is not automatically relevant to this repository's static assembly kernels or GGUF weight residency. Use it only as a design analogy unless oneDNN is deliberately integrated.

### Tinygrad: staged compiler and beam search

Tinygrad documents a pipeline from tensor graph through scheduling, UOp lowering, rendering/compilation, and runtime execution. Its BEAM search happens during lowering and evaluates multiple kernel variants. The project explicitly separates compile time, driver execution time, model/scheduler time, and kernel/codegen time; BEAM increases compile cost by compiling variants. `DEV` can name a device, renderer, and target architecture, and `DEBUG`/`BEAM` expose debugging and search controls. See [developer pipeline](https://github.com/tinygrad/tinygrad/blob/master/docs/developer/developer.md), [speed guide](https://github.com/tinygrad/tinygrad/blob/master/docs/developer/speed.md), and [environment variables](https://github.com/tinygrad/tinygrad/blob/master/docs/env_vars.md).

**Transfer:** classify a bottleneck before optimizing. For `llm.asm`, separately time model load/decode, prompt prefill, token decode, kernel execution, and any future host/device transfer. If tuning is introduced, keep candidate generation, correctness filtering, and timing as distinct stages; include compilation/search overhead in the report.

**Not transferable as-is:** graph fusion, UOp rewrites, GPU command queues, and BEAM are properties of tinygrad's compiler/runtime. Recreating those mechanisms would be a large architecture change and offers no demonstrated benefit to the existing assembly inference path. Tinygrad's `DEV` flag is not a portable CPU feature-dispatch contract for this project.

## Fit to this repository and targets

The project already has a baseline-safe scalar Q4_0 path and runtime-guarded AVX2/FMA/F16C kernels, plus independent reference tests. This aligns with the oneDNN lesson to keep safe fallback behavior explicit and the CUTLASS lesson to verify candidates before timing. It does not yet have an Inkling graph/inference implementation; the recent Inkling work is scalar oracle coverage, not runnable model support.

- **13600K workstation:** AVX2 path can be benchmarked after GPU occupancy is clear. Since oneDNN ISA caps affect only oneDNN, test this project's fallback through its own dispatch controls or a safe-CPU build. Report physical core policy, thread count, frequency/temperature context, and selected implementation.
- **T5500/X5675:** the SSE4.2-class CPU must stay on a baseline-safe path; do not use AVX2 binaries or infer compatibility from oneDNN's behavior. SSH/network reachability currently blocks fresh target inventory and measurements.
- **RTX 5060 Ti:** no GPU profiling or stress benchmark until occupancy clears and the GPU gate passes. NVIDIA docs help shape a future bounded profiler workflow but do not authorize execution.
- **V100s:** physical power, cooling, PSU/cabling, and integration checks plus remote reachability remain prerequisites. Current source/docs do not prove the existing PTX fork supports compute capability 7.0.

## Recommendations and candidate work

1. **Adopt a dispatch-aware benchmark record.** For every run record model/checkpoint hashes, build/commit, CPU/GPU identity, detected ISA/compute capability, actual selected kernel, thread policy, workload lengths, warmup/repetitions, and separate load/prefill/decode metrics. Keep cold-start and steady-state numbers separate.
2. **Keep correctness in front of speed.** Every candidate must pass existing deterministic scalar/compiled-C oracles and model-level logit/quality gates before performance results count. A faster candidate that changes output beyond the gate is rejected.
3. **Bound tuning.** If an autotuner is later approved by prerequisites, generate candidates from explicit safe architecture classes, prune by shape, validate first, measure a bounded number, and persist only under a key containing CPU features, build, kernel version, data type/layout, and shape. Never select a GPU kernel based only on a neighboring architecture's result.
4. **Separate overheads.** Record one-time compilation/model load separately from repeated inference, and report memory/residency/transfer costs where relevant. Avoid using verbose instrumentation in final timed runs; use it for diagnosis, then rerun cleanly.
5. **Do not import code based on this audit.** Reuse design ideas and public documentation. Any future code import requires a pinned commit, license/provenance review, architecture compatibility, and independent correctness/performance validation.

## Next work

P1.159 should audit the repository's current benchmark and dispatch instrumentation, then specify the smallest CPU-only experiment that can validate selected-path observability on the 13600K while preserving the X5675 fallback. GPU experiments remain gated. This audit does not alter implementation or benchmark results.
