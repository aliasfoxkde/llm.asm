# GPU kernel memory and throughput strategy

**Date:** 2026-12-05  
**Status:** source-backed strategy proposal; no CUDA kernel changed, compiled, loaded, or benchmarked.  
**Task:** P2.15 (research/planning only).  
**Targets:** Fedora i5-13600K + RTX 5060 Ti CC12.0; T5500 Xeon X5675 + two V100 CC7.0.  
**Scope:** GPU kernel data movement, quantized GEMM/matvec, attention, dispatch, profiling and validation.

## Executive summary

“Use shared memory and reuse cached data” is a useful hypothesis, not a universal rule. The optimization target is fewer expensive bytes moved per output and enough useful work to cover launch, synchronization and indexing costs. A shared-memory staging pass only helps when its reads are coalesced and data is reused enough to repay the copy, synchronization and shared-memory occupancy cost. For decode matvec, model weights are often streamed once per token; optimizing weight-byte traffic, quantized unpacking, output tiling and L2 reuse can matter more than staging an unreused tile in shared memory. Prefill with multiple token columns offers more activation reuse and is a stronger candidate for shared-memory tiling.

The two NVIDIA targets need distinct paths. The V100 is Volta CC7.0: it has shared memory and FP16 Tensor Cores, but hardware-accelerated global-to-shared `memcpy_async`/`cp.async` is CC8.0+, and the repository's current PTX image targets sm_80. A Volta kernel would need a separately compiled, separately validated path. Hopper TMA/WGMMA examples are not a V100 recipe. RTX CC12.0 is a separate candidate for its own compiler-supported kernels and shape-specific tests. Neither target currently has a passing runtime/load gate, so this proposal does not authorize GPU execution.

## Evidence from primary sources and code

### NVIDIA CUDA guidance

NVIDIA recommends coalesced accesses and describes shared memory as useful for coalescing otherwise strided reads, eliminating redundant global loads, and avoiding wasted bandwidth. The same guide describes asynchronous global-to-shared copies as a way to overlap load and compute and reduce intermediate register use. These are conditional mechanisms; profiler evidence must show the traffic or register bottleneck before adopting them. See [CUDA Best Practices: shared memory and asynchronous copy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory) and [global memory access guidance](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/).

The current CUDA programming guide states that hardware-accelerated global-to-shared `memcpy_async` applies at CC8.0 and newer; lower capabilities fall back to ordinary load/store behavior. Volta CC7.0 has a configurable shared-memory/L1 carveout, but cannot use that Ampere transfer mechanism. See [CUDA async-copy guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html), [compute capability table](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html), and [CUDA 12.0 guide, Volta compute capability 7.x](https://docs.nvidia.com/cuda/archive/12.0.1/cuda-c-programming-guide/index.html#compute-capability-7-x).

### llama.cpp quantized CUDA path

The upstream `ggml-cuda/mmq.cu` and `mmq.cuh` sources dispatch per GGML quant type, choose architecture/configuration-specific tile shapes, load quantized matrix tiles, pair them with Q8 activation representations, compute dot products, and write results. The code has separate configuration selection for Volta-or-newer versus older architectures, plus Blackwell-specific cases. This is a strong reference for keeping packed weights packed, quantizing/packing activations in the format expected by the kernel, and separating host dispatch from device tile/load/dot/store code. It is not drop-in code for this repository's operators, layouts or licensing/provenance needs. See [`mmq.cu`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cu) and [`mmq.cuh`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cuh).

Upstream llama.cpp's current build documentation also exposes forced MMQ versus cuBLAS controls and notes that the choice can trade batch throughput against VRAM use. This supports benchmarking the actual dispatch alternatives by batch/shape rather than assuming one implementation wins everywhere. See [llama.cpp CUDA build and tuning options](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

### CUTLASS and architecture-specific pipelines

CUTLASS examples make architecture boundaries explicit. Its Hopper warp-specialized GEMM example calls out TMA, GMMA, asynchronous transfers, and swizzled CTA ordering; those are Hopper mechanisms and do not apply to V100. CUTLASS's grouped GEMM and profiler can inform expert-batched workload construction and controlled candidate verification, but candidate search must remain bounded because compile/instantiation cost can dominate. See [CUTLASS Hopper warp-specialized GEMM](https://github.com/NVIDIA/cutlass/blob/main/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu), [CUTLASS operators](https://github.com/NVIDIA/cutlass/blob/main/operators/README.md), and [CUTLASS profiler guide](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html).

### Attention and fusion

FlashAttention demonstrates the right IO question for attention: tile Q/K/V into on-chip storage, update online softmax statistics, and avoid writing/re-reading the full attention matrix in HBM. Its algorithm is exact, but any port must match this model's indexed relative bias and sink semantics already captured by P1.212. See [FlashAttention paper](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691).

Kernel fusion is useful when it removes materialized intermediates or launch overhead without causing excessive register pressure, spills, lower occupancy, or numerical drift. The P1.219–P1.221 FFN mix captures also show why aliasing and op-level semantics must be measured before interpreting intermediate buffers: the score output aliases the softmax result in the pinned CPU graph.

### Tinygrad

Tinygrad is most useful here as a compiler/search/observability reference, not as a ready-made CUDA quantized inference kernel. Its current CUDA runtime selects architecture-specific render targets and exposes debug output, while its developer speed guide separates kernel performance, launch/runtime effects, and search/compile overhead. Its speed guide explicitly notes limits in current SRAM staging and L2-awareness, which is a useful counterexample to the idea that every project already has optimal caching. See [tinygrad CUDA runtime](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_cuda.py), [runtime and target selection](https://github.com/tinygrad/tinygrad/blob/master/docs/runtime.md), [speed guide](https://github.com/tinygrad/tinygrad/blob/master/docs/developer/speed.md), and [environment variables](https://github.com/tinygrad/tinygrad/blob/master/docs/env_vars.md).

## Proposed optimization order

1. **Measure the real bottleneck before choosing a technique.** After P0.10 permits an idle/locked RTX baseline, record clean prefill and decode baselines, dispatch, clocks, temperature, power, GPU memory and launch count. Profile representative kernels with Nsight Compute/Systems only after the baseline and safety gates pass. Determine whether each hot operation is bandwidth-bound, compute-bound, launch-bound, occupancy-limited, or transfer-bound.
2. **Improve global-memory traffic first.** Preserve quantized storage in global memory; coalesce loads over packed blocks; avoid per-element gathers and redundant metadata reads; avoid expanding an entire quantized matrix to FP16/FP32 in global memory. Fuse unpack/dequant/scale into the tiled dot path and reuse scale/min metadata at block granularity. Verify output alignment, tails and non-contiguous shapes.
3. **Tune tile reuse by phase.** For decode (small token batch), focus on streaming weight bandwidth, activation packing, cache residency, quantized dot throughput, and launch overhead. For prefill (larger token batch), test tiles that reuse an activation tile across output channels and a weight tile across token columns. Sweep small architecture-valid tile sets; measure shared-memory bytes, register count, spills, occupancy and achieved bandwidth together. Do not optimize occupancy as a standalone metric.
4. **Use shared memory only with a reuse case.** Stage a tile when a CTA/warp group consumes it multiple times or when it repairs uncoalesced accesses. Pad/swizzle layouts where bank conflicts are measured. Compare a direct coalesced-cache path against shared staging. Test only architecture-supported cache policies/L2 persistence with access-pattern evidence and bounded residency; do not assume “cached” means shared memory.
5. **Specialize async pipelines by architecture.** Keep a synchronous shared-memory/warp path available for CC7.0. Use Ampere `cp.async` only on CC8.0+ where alignment, transfer size and profiler evidence support it. Reserve TMA/warp-specialized/cluster pipelines for architectures that actually support them (Hopper+); do not compile one path into the V100 binary. Verify generated SASS/PTX and compiler arch targets.
6. **Fuse where the saved traffic is real.** Candidate fusions include quant unpack + matmul epilogue, bias/scale/activation, gate/up projections, residual operations, and attention softmax/value aggregation. Keep a split reference implementation for numerical checks. Reject a fusion if register spilling, occupancy loss, or altered rounding erases the win.
7. **Use Tensor Cores only where format conversion pays.** V100 and RTX may have Tensor Core capability, but GGUF IQ/Q formats are not automatically native Tensor Core inputs. Measure dequant/pack cost and end-to-end time against integer-dot/custom MMQ and library GEMM paths. Preserve the model's quantization and logit/quality thresholds.
8. **Reduce decode launch overhead only after identifying it.** If launch/host dispatch dominates token latency, prototype graph replay or a bounded persistent decode step. Keep dynamic MoE routing, cancellation, synchronization and state ownership correct; compare useful token latency, not isolated launch count.
9. **Treat expert batching and multi-GPU as separate experiments.** Group routes by expert to reuse expert tiles; measure route-build/scatter overhead and small-group underfill. Compare independent per-GPU workers with model partitioning only after single-device correctness and peer topology tests. T5500 has PHB topology/no NVLink; a 2026-12-05T23:59:17Z read-only refresh found the existing server using 13,532 MiB on GPU0 and reserving 308 MiB on GPU1 ([redacted gate snapshot](../history/evidence/2026-12-05-p2-15-t5500-readonly-gate.txt)).

## Experiment and quality gates

Every candidate experiment must state an operation, shape, data format, hypothesis and metric before coding. First use synthetic inputs with deterministic boundary/alignment tests and a scalar/C oracle; then test actual packed model rows/tensors and pinned upstream outputs; then run full model quality and reliability checks. Only candidates that pass correctness may be timed.

Record the exact source commit, binary, compiler/toolkit, `-arch` target, device CC, model/adapter/hash, workload phase, batch/context, warmup/repeats, raw logs, median/spread, thermals/clocks/power, memory use and profiler counters. Report kernel latency separately from launch and end-to-end prefill/decode. Compare against the best valid baseline, use repeated/interleaved runs, and preserve regressions.

Static/build checks should include warning-clean CUDA compilation, explicit target architecture, generated PTX/SASS inspection, and register/shared-memory report. When hardware is cleared, use Compute Sanitizer (memcheck/initcheck/racecheck/synccheck as applicable), deterministic repeated-run checks, and model-level output/quality validation. CUDA Graph or persistent-kernel paths need their own cancellation, reset, state isolation and error recovery tests.

## Hardware and project gates

- **RTX 5060 Ti:** P0.10 idle/locked runtime and P2.3 repeatable Q8/ternary baseline remain prerequisites. A live user workload has been observed occupying the RTX; no new GPU work is scheduled until the lock-protected idle gate passes.
- **T5500 V100:** P0.7 physical SKU/power/cooling/chassis integration is unresolved, GP1 has a live llama-server reservation, and the current kernel PTX target is sm_80. Do not load modules, run a smoke test, stress, profile or benchmark V100. Research does not clear this gate.
- **Inkling2Loop:** the `llm.asm` model runtime is not implemented. Existing upstream model captures/oracles validate bounded operator slices, not an `llm.asm` GPU backend or full inference.

## Research limitations and next step

This is an implementation strategy, not a performance claim. GitHub `main` pages are rolling references, not revision pins; before adapting code, pin the exact source revision, inspect license/provenance, confirm the architecture contract and add independent parity tests. The next execution task remains the existing P2.3 RTX baseline after P0.10 clears. The first kernel task should be chosen only after profiling identifies the measured bottleneck.
