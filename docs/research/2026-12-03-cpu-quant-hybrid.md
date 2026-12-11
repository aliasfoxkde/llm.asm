# CPU quantization and hybrid CPU/GPU inference research

**Date:** 2026-12-03  
**Status:** Research findings and hypotheses; no new capability is implied.

## Executive assessment

The implementation must target two deliberately different machines:

1. **Fedora workstation:** Intel Core i5-13600K, RTX 5060 Ti 16GB, 32GB RAM. This is the modern AVX2 and compute-capability 12.0 baseline.
2. **Dell Precision T5500:** Intel Xeon X5675, two Tesla V100 16GB GPUs, 96GB RAM reported. This is the legacy SSE4.2, Volta compute-capability 7.0, multi-GPU and larger-host-memory target. Its physical GPU power/cooling compatibility must be validated before stress testing.

Do not build one optimized binary and assume it runs everywhere. Use a safe x86-64 baseline with runtime-dispatched CPU kernels, and GPU kernels selected by detected compute capability. The current PTX fork documents compute capability 8.0+; V100 is CC 7.0 and needs a separately implemented and tested Volta path.

The near-term order is: establish exact hardware/model/source inventories; preserve CPU and GPU reference paths; implement/validate CPU Q4_0; assess GPU Q4 independently; add host-memory table staging and expert residency; test CPU/GPU overlap only after individual paths are measured; then persist autotuned profiles.

See [heterogeneous memory and hardware architecture](2026-12-03-heterogeneous-memory-residency.md) for the authoritative hardware, repository lineage, memory tiers, table-sharing and discovery contracts.

## Repository lineage and porting strategy

The existing working repo is a downstream fork of ryasrk/llm.asm, which itself derives from alesha-pro/llm.asm. Treat alesha-pro as the architectural upstream and ryasrk as the PTX implementation source.

Recommended remotes are:
- origin: aliasfoxkde/llm.asm (preserve current work and branch history);
- upstream: alesha-pro/llm.asm (architectural source of truth);
- ptx: ryasrk/llm.asm (GPU implementation reference).

Adding an upstream Git remote does not change GitHub's fork-parent relationship. Do not migrate or rename the repository during the first implementation phase. First pin both source commits, inspect divergence, and identify the unique GPU/backend code that must be ported. If a direct GitHub fork relationship is still desired after the inventory, plan a deliberate migration of the current work rather than rewriting history casually.

Port selectively from ptx: CUDA Driver API integration, GPU device discovery, PTX kernels, host launch/synchronization, tests, and relevant serving code. Preserve provenance and license headers. Do not wholesale-merge ptx into a newer upstream base. Every imported component needs reference parity and existing regression tests.

## Hardware implications

### Fedora: i5-13600K + RTX 5060 Ti 16GB + 32GB RAM

- Intel lists AVX2 support for the i5-13600K. Confirm the actual runtime flags and OS vector-state support.
- NVIDIA lists the RTX 5060 Ti at compute capability 12.0.
- Use this host for the current PTX path, AVX2 CPU quantization, CPU/GPU staging, low-latency and concurrency work.
- Benchmark P-core/E-core scheduling separately. Do not interpret 20 logical threads as 20 equal-performance CPU cores.
- 32GB system RAM constrains large model-side lookup tables. A table that approaches or exceeds available memory must use file-backed mapping, bounded page cache, row gathering, and device-local hot-row caches rather than trying to pin the full table.

### Dell T5500: Xeon X5675 + 2× V100 16GB + 96GB reported

- Intel lists SSE4.2 for the X5675; AVX2 must not be assumed. Build a scalar/SSE-compatible baseline and dispatch optimized kernels at runtime. A binary globally compiled for AVX2 is not an acceptable compatibility path.
- NVIDIA lists the V100 at compute capability 7.0. The PTX fork's documented 8.0+ minimum excludes it as currently described. Implement and test a Volta-specific kernel path or leave the V100 backend marked unsupported.
- Dell's T5500 documentation describes PCIe Gen2 x16 graphics slots rated up to 150W. NVIDIA's V100 PCIe 16GB product brief specifies PCIe Gen3 x16 and 250W board power. Verify exact card variants, auxiliary power, PSU/cabling, cooling and slot topology before dual-GPU load testing.
- The reported 96GB memory configuration must be verified in BIOS, dmidecode and the OS. Do not assume the reported capacity, DIMM topology or memory bandwidth without measurement.
- Do not assume NVLink or GPU peer-to-peer access. Query peer-access capability for both ordered GPU pairs and verify the physical interconnect.

The two machines should share a workload and manifest, not necessarily the same executable or GPU implementation. A feature may be supported on one target and blocked/unsupported on the other.

## Why Q4 may help—and why speedup is not 2x or 4x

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

Preserve model-specific high-sensitivity tensors at higher precision when evidence supports it. For the Pi-adapted Inkling target, retain the adapter's specified attention tensors at the repository's specified precision as the initial quality baseline; test lower precision only as a separately labeled experiment.

## CPU and GPU compute are separate resources

A CPU worker cannot simply be appended to the GPU's CUDA thread count. CPU and GPU execute different kernels, have different memory systems, and synchronize through host/device buffers.

A CPU can schedule a GPU kernel using an expert that is already resident in VRAM. The expert weights remain in VRAM and the GPU reads them; the CPU only prepares/dispatches work and handles synchronization. The CPU does not perform its own SIMD matrix math directly on those VRAM-only weights. If the CPU must execute the expert, it needs a host-resident copy or an explicitly staged representation.

Potential hybrid strategies, in increasing complexity:

1. **CPU fallback:** run the whole model on CPU when GPU execution is unavailable or not selected.
2. **CPU-assisted staging:** CPU handles metadata, lookup, routing, weight paging, tokenization, scheduling, and preparation while GPU performs tensor-heavy work.
3. **Expert placement:** retain hot experts on GPU and keep cold/overflow experts in host memory; stage selected experts when needed.
4. **Layer/operator partitioning:** assign work to CPU and GPU, then synchronize at explicit activation boundaries.
5. **Concurrent expert execution:** split independent expert computations across CPU and GPU only when transfer and synchronization costs are lower than the saved GPU time.

The initial hybrid target should be expert placement/staging and measured CPU fallback, not arbitrary per-layer splitting. Start with separate queues and an explicit work-item contract. CPU and GPU can process different selected experts concurrently if output aggregation is correct and the scheduling overhead is repaid.

### Required runtime mechanics

- Explicit CPU and per-GPU work queues with bounded in-flight work.
- Per-device memory accounting and transfer-byte telemetry.
- Stable tensor ownership and explicit synchronization/fences.
- Pinned host buffers only where measurements justify them.
- Hot-expert residency cache with frequency-aware eviction and hysteresis.
- No duplicate expert loads for the same in-flight request.
- Backpressure when host RAM, VRAM, PCIe bandwidth, or CPU capacity is saturated.
- A deterministic CPU-only reference path for parity tests.
- A hard-off switch for experimental hybrid scheduling.

## Shared n-gram / PLE table across CPU and multiple GPUs

A single immutable host-side table can be the canonical source for the CPU and all GPUs. CUDA supports page-locked host memory for asynchronous copies and mapped access from all GPUs in a system. Each GPU receives its own mapping/pointer to the shared host allocation. This is not the same as a shared VRAM allocation: device accesses to mapped host memory cross the CPU-GPU interconnect, with higher latency and lower bandwidth than device-local memory.

Preferred design:
- canonical read-only mmap/file-backed source or immutable host allocation;
- CPU reads and gathers rows from the same source;
- bounded pinned staging windows, not necessarily the entire table;
- per-GPU asynchronous copy queues;
- per-GPU VRAM cache for frequent rows;
- direct mapped-host kernel reads retained as a benchmark candidate for sparse/low-reuse access;
- explicit cache coherence and ownership if the table ever becomes mutable.

For large or random-access tables, repeated GPU reads over PCIe may be slower than CPU row-gather plus batched H2D. Benchmark both against the actual lookup pattern. The Fedora 32GB host may require on-demand mmap/page-cache operation; the T5500's reported 96GB may keep a larger working set resident, subject to verification and competition with model weights/KV.

Distinguish three mechanisms:
1. model-trained PLE/Engram n-gram embedding table;
2. runtime prompt lookup / n-gram draft cache used for speculative decoding;
3. DFlash2 draft-model weights and state.

They have different contents, access patterns and lifetimes. Inspect the actual model/checkpoint before defining a common table abstraction. NVIDIA's current NeMo documentation describes Qwen3.8-Flash-Next raw-token Engram/Ple table components; use that as an architectural reference, not as proof that a different checkpoint has identical table layout or size.

## Inkling-specific unknowns to resolve

Before claiming support, inspect exact model repository revisions and files:

- Model config, architecture identifier, tokenizer and chat template.
- Total parameter count, active parameter count, expert count, experts selected per token, shared experts, and routing behavior.
- Tensor inventory, names, dimensions, tensor-type IDs, alignment and offsets for each GGUF variant.
- Any looped/recurrent or multi-pass execution structure, including state carried between passes.
- Pi adapter tensor names, shapes, scaling, target modules, and required precision.
- DFlash2 draft model/config and exact target hidden-state contract.
- Any PLE/Engram table file or tensor: exact size, dtype, row count, row width, hash/indexing algorithm and access locality.

The 26.4B total / approximately 3.4B active figures are working target assumptions until confirmed against the exact model metadata. Do not infer runtime memory from active parameter count alone: all experts may still need to be stored somewhere, even though only a subset is evaluated per token.

## Benchmark interpretation

Report separately:

- CPU-only decode and prefill on both CPUs.
- GPU-only decode and prefill on the RTX 5060 Ti and each V100.
- Single-V100 versus dual-V100; independent requests versus any supported model parallel mode.
- Hybrid decode and prefill.
- Aggregate tokens/sec across concurrent sessions.
- Per-session tokens/sec and tail latency.
- Time to first token and time to first useful result.
- Host RAM, resident set, page faults, CPU utilization and memory bandwidth.
- VRAM, GPU utilization, PCIe traffic, expert-cache and table-cache hit rates, transfer time.
- Quantization quality metrics and task-level correctness.

Always distinguish model weight quantization from KV-cache quantization, PLE table precision, and speculative-draft quantization. Vary them independently before testing interactions.

## Primary technical references

- [Upstream alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)
- [PTX fork ryasrk/llm.asm](https://github.com/ryasrk/llm.asm)
- [Intel i5-13600K specifications](https://www.intel.com/content/www/us/en/products/sku/230493/intel-core-i513600k-processor-24m-cache-up-to-5-10-ghz/specifications.html)
- [Intel Xeon X5675 specifications](https://www.intel.com/content/www/us/en/products/sku/52577/intel-xeon-processor-x5675-12m-cache-3-06-ghz-6-40-gts-intel-qpi/specifications.html)
- [NVIDIA compute capability table](https://developer.nvidia.com/cuda/gpus) and [legacy table](https://developer.nvidia.com/cuda/gpus/legacy)
- [Dell T5500 specification](https://i.dell.com/sites/csdocuments/Shared-Content_data-Sheets_Documents/en/aa/dell_precision_t5500_specsheet.pdf)
- [NVIDIA V100 PCIe 16GB brief](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/Tesla-V100-PCIe-Product-Brief.pdf)
- [CUDA mapped host memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html)
- [NVIDIA NeMo Qwen3.8-Flash-Next Engram/Ple components](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/qwen3_8_flash_next/engram)
