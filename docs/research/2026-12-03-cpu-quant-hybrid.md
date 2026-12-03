# CPU quantization and hybrid CPU/GPU inference research

**Date:** 2026-12-03  
**Status:** Research findings and hypotheses; no new capability is implied.

## Executive assessment

Lower-bit weights are a credible route to improving CPU inference and increasing the number of model experts or concurrent sequences that fit in memory. They do not produce a fixed 2x or 4x end-to-end speedup. The result depends on the limiting resource, quantized dot-product kernels, dequantization cost, memory hierarchy, active-expert access pattern, and workload.

The most promising near-term path is to establish a reproducible CPU Q8 baseline, port or adapt the upstream Q4_0/Q4_K implementation into this fork behind explicit format/version gates, then compare quantization and kernel variants. Only after CPU and GPU paths are independently correct should we test hybrid execution.

## Repository facts verified during planning

- This repository is the user's fork of `ryasrk/llm.asm`, a PTX CUDA implementation derived from `alesha-pro/llm.asm`.
- The fork's current GPU guide documents Q8_0 weights for dense Qwen-style models and a dedicated 2-bit ternary path. It documents FP32, FP16, and INT8 KV variants. It does not document general Q4 CUDA weights or Inkling support.
- The fork also retains a Linux CPU executable path. It is built and run as a normal Linux process; bare-metal boot is a separate project phase.
- The newer upstream `alesha-pro/llm.asm` inference guide describes `.asmbin` v4 Q4_0 and Q4_K weights, Q4 matmul/dequantization tests, and mixed Q4/Q8 projection groups. This is a reference to inspect and port selectively, not evidence that the code is already present in this fork.
- Upstream's documented Q4 row packing and file-format details must be checked against the exact upstream commit before porting. Do not copy format assumptions from a moving `main` branch without pinning a commit.

## Why Q4 may help—and why the speedup is not 2x or 4x

For a large weight matrix, Q4 stores roughly half as many weight bits as Q8. Metadata, scales, alignment, and tensors retained at higher precision reduce the exact ratio. A 4-bit representation is not four times smaller than 8-bit; it is approximately half the bits per weight.

Expected performance depends on the bottleneck:

1. **Memory-bandwidth-bound CPU decode:** fewer bytes read per multiply can increase throughput. Near-2x is an optimistic ceiling for the weight-traffic component, not a guaranteed end-to-end result.
2. **Compute-bound kernels:** Q4 can be slower if unpacking, scale handling, or dequantization costs more than the saved memory traffic. Native packed integer dot products and careful SIMD layout matter.
3. **Cache-bound execution:** smaller matrices may fit better in LLC, improving reuse. This is hardware- and shape-dependent.
4. **MoE routing:** only selected experts perform compute for a token, but the runtime still needs to locate, map, stage, or retain those expert weights. Smaller expert tensors can improve residency and reduce transfer volume.
5. **Concurrent sequences:** a smaller model footprint may free memory for KV state, more active sequences, or a larger working set. Aggregate throughput may improve even if single-sequence decode barely changes.
6. **Quality:** lower-bit quantization can alter logits and generated trajectories. Evaluate per-layer/per-projection error, perplexity where applicable, deterministic output behavior, and task-level correctness.

A 4x gain from Q8 to Q4 is not implied by bit width. Such a result would require additional effects—e.g. cache-fit changes, a different compute path, or removal of an unrelated bottleneck—and must be demonstrated.

## Quantization experiment matrix

Start with formats that can be implemented and verified cleanly:

| Tier | Candidate | Purpose |
|---|---|---|
| Reference | BF16/F16 source where practical | Quality reference and export validation |
| High quality | Q8_0 | Existing fork baseline |
| Midpoint | Q6_K / Q5_K where feasible | Quality/performance frontier |
| 4-bit baseline | Q4_0 | Simple packed format and upstream kernel reference |
| 4-bit quality | Q4_K / Q4_K_M where supported | Better block quantization / imatrix experiments |
| Aggressive | IQ3_XXS, IQ3_S, Q2_K variants | Later GGUF compatibility and memory experiments |

Do not promise every GGUF quant type in the first milestone. First inventory the exact tensor-type IDs in the selected Inkling files and build an explicit supported-type matrix. Mixed quantization should be a deliberate per-tensor policy, not an implicit guess.

Preserve model-specific high-sensitivity tensors at higher precision when evidence supports it. For the Pi-adapted Inkling target, retain the adapter's attention tensors at the repository's specified precision as the initial quality baseline; test lower precision only as a separately labeled experiment.

## CPU and GPU compute are separate resources, not one thread pool

A CPU worker thread cannot simply be appended to the GPU's CUDA thread count. CPU and GPU execute different kernels, have different memory systems, and synchronize through host/device buffers.

Potential hybrid strategies, in increasing complexity:

1. **CPU fallback:** run the whole model on CPU when GPU execution is unavailable or not selected.
2. **CPU-assisted staging:** CPU handles GGUF parsing, routing metadata, weight paging, tokenization, scheduling, and preparation while GPU performs the tensor-heavy work.
3. **Expert placement:** retain hot experts on GPU and keep cold/overflow experts in host memory; stage selected experts when needed.
4. **Layer/operator partitioning:** assign independent work to CPU and GPU, then synchronize at explicit activation boundaries.
5. **Concurrent expert execution:** split independent expert computations across CPU and GPU only when transfer and synchronization costs are lower than the saved GPU time.

The initial hybrid target should be expert placement/staging and measured CPU fallback, not arbitrary per-layer splitting. CPU execution of experts may be useful if GPU memory is constrained or the GPU is waiting, but it can lose badly if every token requires PCIe transfers and synchronization.

### Required runtime mechanics

- Explicit CPU and GPU work queues with bounded in-flight work.
- Per-device memory accounting and transfer-byte telemetry.
- Stable tensor ownership and explicit synchronization/fences.
- Pinned host buffers only where measurements justify them.
- Hot-expert residency cache with LRU/frequency-aware eviction and hysteresis.
- No duplicate expert loads for the same in-flight request.
- Backpressure when host RAM, VRAM, PCIe bandwidth, or CPU capacity is saturated.
- A deterministic CPU-only reference path for parity tests.
- A hard-off switch for experimental hybrid scheduling.

## Inkling-specific unknowns to resolve

Before claiming support, inspect the exact model repository revisions and files:

- Model config, architecture identifier, tokenizer and chat template.
- Total parameter count, active parameter count, expert count, experts selected per token, shared experts, and routing behavior.
- Tensor inventory, names, dimensions, tensor-type IDs, alignment and offsets for each GGUF variant.
- Any looped/recurrent or multi-pass execution structure, including state carried between passes.
- Pi adapter tensor names, shapes, scaling, target modules, and required precision.
- DFlash2 draft model/config and exact target hidden-state contract.

The 26.4B total / approximately 3.4B active figures are working target assumptions until confirmed against the exact model metadata. Do not infer runtime memory from active parameter count alone: all experts may still need to be stored somewhere, even though only a subset is evaluated per token.

## Benchmark interpretation

Report separately:

- CPU-only decode and prefill.
- GPU-only decode and prefill.
- Hybrid decode and prefill.
- Aggregate tokens/sec across concurrent sessions.
- Per-session tokens/sec and tail latency.
- Time to first token and time to first useful result.
- Host RAM, resident set, page faults, CPU utilization and memory bandwidth.
- VRAM, GPU utilization, PCIe traffic, expert-cache hit rate and transfer time.
- Quantization quality metrics and task-level correctness.

Always distinguish model weight quantization from KV-cache quantization and speculative-draft quantization. They affect different parts of the system and must be varied independently before testing interactions.
