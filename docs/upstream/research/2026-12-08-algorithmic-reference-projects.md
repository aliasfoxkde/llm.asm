# Algorithmic research from external inference and edge runtimes

**Captured:** 2026-12-08  
**Purpose:** extract algorithmic and systems-design lessons that can be independently reimplemented in NASM/PTX or used to improve the fork's future architecture. No third-party code is to be copied by this workstream.

## Executive conclusion

The five requested repositories are complementary references, not competing candidates for a wholesale port:

- **Basalt** is the closest systems-level comparison for current target workloads: Blackwell inference, Inkling/Qwen models, mixed-precision experts, CPU/GPU expert execution, elastic residency, multi-card execution and block speculative decoding.
- **vLLM** is the strongest reference for serving architecture: paged KV ownership, admission, continuous batching, chunked prefill, prefix reuse, asynchronous offload and expert-parallel balancing.
- **llama.cpp** is the most useful portable implementation/reference for GGUF semantics, tensor quantization, CPU/GPU fallback, MoE expert caching and a broad set of speculative-decoding methods.
- **tinygrad** is a useful high-level laboratory for operator decomposition, graph capture, code generation, scheduling search and mathematical prototyping before committing to hand-written PTX.
- **LiteRT plus LiteRT-LM** are relevant to future mobile/edge deployment. LiteRT defines a stable accelerator/compiler plugin boundary; LiteRT-LM supplies the actual LLM execution and orchestration layer.

The correct extraction method is: understand the algorithm and state machine, write a source-backed specification, prototype numerical behavior in a small independent reference, map it to the current NASM/PTX constraints, then implement one independently testable vertical slice only after the relevant active phase has cleared. The research lane must not implement the overlapping runtime, residency, batching or speculative features while other agents own those phases.

## Research priority and transfer fit

| Priority | Reference | Most relevant concepts | Transfer potential | Immediate action |
|---|---|---|---|---|
| P0 | Basalt | Inkling semantics, expert tiers, adaptive promotion, prompt loans, KV budgeting, DFlash2/DSpark | High for architecture research; hardware-specific kernels are not portable | Deep-dive its Inkling and MoE scheduling path; do not implement against active P1/P3/P7 |
| P0 | llama.cpp | GGUF/quant semantics, MoE cache/direct-I/O, CPU share of cache misses, speculative methods | High as a portable oracle and algorithm source | Map the exact data layouts and cache state machine |
| P0 | vLLM | KV ownership boundaries, async offload, paged cache, admission and expert balancing | High for architecture and serving control logic | Extract the scheduler/worker/manager contracts |
| P1 | tinygrad | JIT graph capture, scheduling/BEAM search, operator composition, DSpark verification | High for low-cost prototypes; no direct production dependency | Use as a mathematical/prototyping reference and inspect its verification rules |
| P1 | LiteRT / LiteRT-LM | Out-of-tree NPU plugins, stable C ABI, async dispatch, metadata-gated accelerators, mobile packaging | Medium for future mobile architecture | Establish exact-device feasibility; do not assume SM6475 support |

## 1. Basalt — closest systems-level reference

**Source pin:** [jesdga95/basalt](https://github.com/jesdga95/basalt), main at 50ec80224101442965868b5868c9f05ae31cc383.  
**Primary sources:** [README](https://github.com/jesdga95/basalt/blob/50ec80224101442965868b5868c9f05ae31cc383/README.md), [Inkling 2 model notes](https://github.com/jesdga95/basalt/blob/50ec80224101442965868b5868c9f05ae31cc383/docs/models/inkling2.md), [Inkling precision notes](https://github.com/jesdga95/basalt/blob/50ec80224101442965868b5868c9f05ae31cc383/docs/precision/inkling2.md), [Qwen3.8-27B model notes](https://github.com/jesdga95/basalt/blob/50ec80224101442965868b5868c9f05ae31cc383/docs/models/qwen38-27b.md), [running and concurrency](https://github.com/jesdga95/basalt/blob/50ec80224101442965868b5868c9f05ae31cc383/docs/running.md), [model router](https://github.com/jesdga95/basalt/blob/50ec80224101442965868b5868c9f05ae31cc383/docs/configuration/models.md).

### Why it matters

Basalt explicitly targets Blackwell GPUs and documents Qwen3.8, Qwen4, Inkling 2 Mini, DeepSeek and other modern architectures. It describes running some MoE experts in system RAM while the rest stay in GPU VRAM, optional multi-GPU execution, different KV formats, model swapping and DFlash/DSpark/MTP draft paths. Its current README specifically lists RTX 5060 Ti among tested/used Blackwell configurations and requires CUDA 13 and compute capability 12.0. This makes it a strong *systems behavior* comparison for the RTX 5060 Ti target.

It is not a compatible runtime for the T5500 V100: the Blackwell-specific precision and kernel paths cannot be treated as Volta-compatible. The C++/CUDA implementation is not a source to transplant into the pure NASM/PTX project.

### A. Inkling architecture semantics

Basalt's Inkling 2 notes describe 24 physical layers, with a prelude, a repeated core and a coda. The core executes three times, yielding 48 visits per token. Each visit has distinct cache and short-convolution state. Later core passes mix messages from the previous pass through learned controllers. The documented attention residual is a learned softmax mix over completed six-layer blocks and the current block, not a simple residual add. The model combines full-attention visits, sliding-window visits, short convolution, relative bias, per-head sink values, output gates and top-k MoE routing.

**Research use:** compare this independently implemented execution topology with the pinned model-source graph and the current P1 evidence ledger. It is a cross-implementation cross-check for ordering, state lifetime and architecture semantics, not an oracle for arithmetic. Record any discrepancy with exact model revision, tensor role and source path.

**Do not duplicate:** the current Phase 1 work already validates Inkling operators and graph slices. The Phase 7 handoff owns connecting them into a runtime.

### B. Mixed precision and artifact packing

Basalt documents a deliberately heterogeneous Inkling pack: routed experts in native NVFP4 for some layers and MXFP8 for others; dense projections in Q8_0; BF16 embedding and head data; F32 norms/router/small tensors; BF16 loop controllers; and separate BF16 vision and DSpark components. Its converter reads the checkpoint, quantization metadata, tokenizer and template rather than assuming one global quantization type.

The transferable principle is **precision by tensor role and error budget**, not a single model-wide quant label. An artifact manifest should record for each tensor: source dtype and quant type, stored representation, group/block scale layout, accumulation type, conversion rounding rule, role, architecture consumer, and validation result. A runtime should reject unsupported role/type combinations before execution.

Basalt's quality notes separately measure the precision cost of weight and KV choices. The documented examples show that changing a projection's format can cost more quality than expected from nominal bit width, and that keeping one tensor in higher precision may be worth the bandwidth. This supports a per-tensor quality/performance allocation process, not heuristic format substitution.

### C. Expert residency and CPU/GPU overlap

Basalt describes a detailed expert-tier state machine:

1. Start with a model-derived expert-frequency profile.
2. If the requested context does not fit with all experts resident, move the least-routed experts to page-locked host RAM.
3. After GPU routing, publish the expert IDs and input rows needed by CPU-resident experts.
4. A CPU coordinator executes those expert rows while the GPU computes GPU-resident experts.
5. A completion ticket identifies the matching visit before the GPU consumes the CPU result.
6. A watchdog can release a stalled wait.
7. Runtime routing statistics update the hot set, with rebalancing at bounded token intervals.
8. During GPU decode windows, idle prompt-path buffers can be used as temporary staging for expert promotions.
9. As KV cache grows, expert copies can be demoted; when a conversation resets or uses a compacted prefix, experts can be promoted back.

This is a useful concrete example of the state and ownership rules missing from a simplistic “move cold weights to RAM” design. It also exposes the real cost: route metadata, staging, pinned buffers, asynchronous completion, stale generation protection, cache-growth policy, deterministic scheduling boundaries and recovery after an allocation failure.

**Research extraction required:** draw the complete state machine, including state owner, transition trigger, bytes moved, synchronization event, cancellation path, timeout behavior, rollback, and whether the transition can change numerical summation order. Then compare it with the existing P3.8 cache, P3.10 residency metadata and P3.13 staging tasks. Do not create parallel implementations.

### D. Adaptive expert placement

The documented policy starts with an offline profile and refines it from observed kept-token expert lookups, with a decayed history and layer-visit correction for repeated loop layers. The engine periodically promotes hotter same-size experts and demotes colder ones. The profile and runtime counters serve different purposes: the profile provides a cold-start prior; runtime data adapts to the actual prompt/workload.

Potential reusable algorithm:
- rank experts by expected cost avoided, not raw frequency alone;
- include expert byte size, CPU compute latency, GPU upload latency, PCIe bandwidth, cache pressure and layer visitation rate;
- apply hysteresis and bounded copy budgets to avoid placement oscillation;
- maintain immutable generation-tagged leases so a route cannot consume a buffer that was demoted/reused;
- make all placement changes occur at explicit decode-window boundaries so token execution sees a stable expert map.

The exact Basalt score formula and thresholds must be checked against its implementation before claiming equivalence. The documentation describes its behavior but does not independently validate the best policy for this fork.

### E. KV cache formats and memory planning

Basalt documents FP16, INT8, FP8 and NVFP4 cache variants, with different scale granularity and optional Hadamard rotation for low-bit key/query representations. It also distinguishes full-attention cache from fixed sliding-window rings. The important transferable ideas are:
- account memory by attention type and state lifetime;
- treat cache format as a defined encode/decode contract;
- apply transformations symmetrically to query/key when the math requires it;
- benchmark prompt and decode separately because their access patterns differ;
- report quality and throughput for each cache format, not just bytes saved;
- perform a complete startup memory plan including graph/scratch/module headroom.

Do not port Basalt's exact FP4/Hadamard parameters without deriving them from the target model and independently validating output drift.

### F. One-card, peer and split execution

Basalt differentiates:
- **peer:** the main card owns layer execution while a second card computes selected experts or participates in prompt processing;
- **split:** cards own contiguous layer ranges and communicate intermediate activations through host-pinned buffers.

It prices placements using host-link cost and workload behavior, and documents that peer execution can alter prompt accumulation order while a fully resident/decode path may remain exact. Split execution has explicit crossings and a measurable latency cost.

This is valuable for design review of the user's two-V100 T5500, but Basalt's RTX 5090/5060 Ti bandwidth and feature measurements do not predict V100 behavior. The fork's current T5500 physical/power gates remain authoritative. Research only until the existing P2/P3 owners authorize a device-specific experiment.

### G. Request slots and model router

Basalt documents admission against a shared KV pool, longest-prefix slot selection, session affinity, LRU fallback, checkpoint retention, prompt chunks running beside active decode slots, model swap queueing, parked models and idle sleep. A valuable distinction is that context capacity, concurrent slot count and per-slot scratch reservations are related but not interchangeable. The server must reserve for the worst configured batch window while allowing one slot to use the full context.

The current fork already has an OpenAI-compatible server, engine pool and prefix reuse. A comparison can inform future server scheduling, but this workstream must not alter scripts/server.py or current API behavior.

### H. Speculative decoding

Basalt's Qwen3.8-27B guide describes a DFlash 2 block drafter, a default draft window, a fixed block of draft rows and a wider follow-up block when earlier drafts were accepted. It documents a selector-confidence rule for choosing the window and suffix drafting from repeated context. The model-specific guide should be checked for exact block size, draft width, and whether a given measurement is greedy or probabilistic.

The useful algorithmic questions are:
- how the selector confidence maps to proposed draft width;
- how the target's hidden states are injected;
- how accepted prefixes are committed to target KV and recurrent state;
- how rejected suffixes are discarded without corrupting target state;
- how prompt and decode paths differ;
- how draft work is batched across requests without making each request's result depend on batch neighbors.

Basalt's Inkling documentation describes a DSpark drafter; it must not be conflated with the Qwen3.8 DFlash2 draft. The user's native Inkling DSpark and selected DFlash2 path are distinct methods.

## 2. vLLM — serving, KV and offload architecture

**Source pin:** [vllm-project/vllm](https://github.com/vllm-project/vllm), main at bcf33c0fe2389ad9ad19033a0d3a6a99e1d45e90.  
**Primary sources:** [README](https://github.com/vllm-project/vllm/blob/bcf33c0fe2389ad9ad19033a0d3a6a99e1d45e90/README.md), [KV offload architecture](https://github.com/vllm-project/vllm/blob/5799338f25e53178765f3878425e29b81eedd6ad/vllm/v1/kv_offload/ARCHITECTURE.md), [DFlash Qwen3 implementation](https://github.com/vllm-project/vllm/blob/5799338f25e53178765f3878425e29b81eedd6ad/vllm/model_executor/models/qwen3_dflash.py), [EPLB configuration](https://github.com/vllm-project/vllm/blob/bcf33c0fe2389ad9ad19033a0d3a6a99e1d45e90/vllm/config/parallel.py).

### A. Paged KV and continuous scheduling

PagedAttention is the primary reference for managing K/V blocks independently of request length. The serving system separates request lifecycle from physical KV allocation, allowing prefix sharing, dynamic block allocation and continuous batching. Chunked prefill helps keep long prompt reads from monopolizing GPU execution while decode requests are latency-sensitive.

Transferable design questions:
- what unit is allocated and released;
- how prefix blocks are shared and reference-counted;
- how sequence position maps to blocks;
- how preemption preserves state;
- how decode and prefill work are interleaved;
- how scheduler admission accounts for per-request KV and temporary buffers.

Do not recreate all of vLLM's scheduler in this fork. Select only mechanisms required by measured concurrency workloads.

### B. KV offload ownership boundaries

The current vLLM KV-offload architecture document is unusually valuable because it states what each component owns and must not know. It separates:
- core scheduling and GPU block allocation;
- a narrow connector contract;
- scheduler-side key lookup and request state;
- manager-side cache index, refcounts and eviction policy;
- worker-side actual byte movement;
- storage tiers and secondary-tier transport;
- async completion events and metrics.

The architecture explicitly keeps blocking I/O and byte movement off the scheduler thread. Managers reason about keys and references; workers touch device memory. Tier policies are separate from connector mechanics. Failure and backpressure are represented as events/MISS results rather than hidden blocking.

This maps cleanly to a small systems-engineering principle for NASM/PTX: keep scheduling metadata, memory ownership, transfer execution and completion tracking separate. A future runtime can implement these as small C structs and function tables without adopting Python, PyTorch or vLLM's connector API.

### C. Expert parallel load balancing

vLLM's EPLB configuration includes a rolling expert-load measurement window and a separate rebalancing interval. It supports redundant experts and explicit placement strategy. Its all-to-all backend selection is conditioned on measured deployment topology and available backend support rather than a universal hard-coded choice.

Transferable lesson: topology-aware dispatch and expert balancing should be selected from measured hardware characteristics, with a known fallback. Do not equate a scheduler-level decision to share experts with actual movement of model bytes or compute placement.

### D. DFlash implementation boundary

The DFlash Qwen3 code documents that context K/V rows are inserted into the cache before the draft forward pass; the DFlash layer then attends over only the query tokens. It also resolves per-layer causal and sliding-window attention behavior from model configuration and refuses missing required window metadata.

Transferable lesson: DFlash is not merely “run a small model then verify.” Draft architecture, context injection, causality, layer window shape, cache ownership and target verification are explicit compatibility contracts.

## 3. llama.cpp — portable inference semantics and numerical reference

**Source pin:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), master at 218c576c89c83293a58d2d6169a93c0ec39c8b1a.  
**Primary sources:** [README](https://github.com/ggml-org/llama.cpp/blob/218c576c89c83293a58d2d6169a93c0ec39c8b1a/README.md), [speculative decoding guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md), [MoE cache/direct-I/O change](https://github.com/ggml-org/llama.cpp/commit/e58e016242d9ce64ccd35574422a1fb07a62697e).

### A. GGUF and quantization semantics

llama.cpp/ggml is the first comparison point for GGUF metadata, tensor type traits, quant block layouts, dequantization behavior, row-dot operators, model tensor naming and architecture dispatch. Use its code and tests to understand file compatibility and establish independent numerical oracles. Do not assume that a model loading in llama.cpp automatically maps to an equivalent tensor layout or execution graph in this fork.

Maintain separate maturity fields for:
- GGUF parsing;
- quant type recognition;
- payload and scale decoding;
- row-dot or matrix operator;
- model loader and tensor-role mapping;
- architecture graph execution;
- tokenizer/template handling;
- adapter semantics;
- end-to-end output parity.

### B. MoE cache plus CPU share

The recent MoE direct-I/O change describes a hybrid cache-miss path:
- GPU cache hits execute on the device;
- an optional CPU share computes some host-resident misses while the GPU computes hits;
- remaining misses are uploaded to the device;
- for models larger than RAM, the reader can use direct/unbuffered I/O into a ring of pinned slots;
- multiple read threads fill slots and uploads begin as soon as a slot is ready, overlapping storage reads and PCIe transfers;
- direct I/O is selected only in the regime where pageable mmap faults become more expensive than the direct path, and it can be forced for experiments.

The documented threshold is tied to model memory relative to available RAM/cgroup memory. The 64 MiB-per-GPU pinned ring and eight-reader policy are implementation choices for that project, not values to copy blindly.

This is a particularly useful reference for the T5500's large host RAM and for future cold-expert staging. The active P3.13 work owns any such implementation. The independent agent should produce a trace and benchmark comparison, not modify that code.

### C. Speculative algorithms are distinct

The current llama.cpp speculative guide distinguishes:
- standalone draft models;
- EAGLE-3 drafts using target hidden states;
- DFlash block diffusion;
- DFlash2 with a local convolution and candidate selector;
- DSpark with a semi-autoregressive Markov head;
- LiliCorr candidate scoring;
- n-gram and suffix lookup methods.

DFlash2's selector and DSpark's Markov head are different learned mechanisms. They require different head metadata, verification and sampling logic. The guide documents probabilistic draft sampling via rejection sampling. The target model must remain distribution-correct even when draft tokens are accepted or rejected.

The fork must not implement all speculative families behind a single ambiguous “draft” interface. Define explicit algorithm IDs and draft metadata schemas.

### D. Recent model fixes as a moving architecture signal

The pinned current history includes a Qwen4 experimental fused-QKV fix. This is a reminder that model tensor grouping and source semantics evolve; refresh upstream and pin model revisions before comparing a format or operator path. Do not assume a Qwen4 architecture stays fixed because an earlier checkpoint parsed.

## 4. tinygrad — compiler, kernel search and mathematical prototypes

**Source pin:** [tinygrad/tinygrad](https://github.com/tinygrad/tinygrad), master at 3357fd6231c9e986e80b34ef155d6dbbcf6507a.  
**Primary sources:** [README](https://github.com/tinygrad/tinygrad/blob/3357fd6231c9e986e80b34ef155d6dbbcf6507a/README.md), [LLM model implementation](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/llm/model.py), [DSpark implementation commit](https://github.com/tinygrad/tinygrad/commit/a0ba7a13bde6810aa4abb5b59ae74f5e8e14af33), [layout and scheduling guide](https://github.com/tinygrad/tinygrad/blob/3357fd6231c9e986e80b34ef155d6dbbcf6507a/docs/developer/layout.md).

### A. Graph and kernel development model

tinygrad combines tensor semantics, a compiler IR, graph/JIT execution and device code generation. Its project documentation describes lowering passes, scheduling and BEAM search over kernel implementations. This is an excellent research environment for testing whether an operator fusion, tile schedule or data layout is mathematically valid before a hand-written PTX implementation is attempted.

Possible transfer:
- generate candidate tile/split/warp layouts;
- estimate register/shared-memory costs;
- inspect intermediate IR and generated device code;
- compare candidate schedules with a small deterministic oracle;
- use tinygrad as a prototyping oracle, then independently port only a proven useful schedule.

Do not import its tensor compiler or create a general compiler subsystem in llm.asm. The project's low-level constraints and intended zero-runtime footprint are different.

### B. DSpark and verification

The DSpark commit adds target-hidden-state capture, a DFlash-style block drafter, a Markov context/head and a draft verification helper. Its verifier includes greedy comparison and probabilistic acceptance/rejection behavior. The implementation is useful for understanding how block proposals are built and how rejected drafts recover target samples.

Extract the mathematical acceptance rules, tensor shapes and state commits into a small independent specification. Validate against llama.cpp and a pinned reference implementation; do not take a single framework implementation as the sole oracle.

### C. Optional custom-kernel fallback

The LLM implementation supports custom quantized kernels for eligible devices and falls back to the general tensor math path when the custom route is unavailable or ineligible. This is a useful model for staged kernel specialization: keep a readable reference path, define eligibility by shape/type/device, and reject silent changes to numerical behavior.

## 5. LiteRT and LiteRT-LM — future mobile and accelerator boundaries

**Source pins:** [LiteRT](https://github.com/google-ai-edge/LiteRT) at c66332f44f779162a453d791abd465a11b8fbbdb; [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) at a06adfc2a74c3d7dc6aa8ed7ab6cdf862610297a.  
**Primary sources:** [LiteRT README](https://github.com/google-ai-edge/LiteRT/blob/c66332f44f779162a453d791abd465a11b8fbbdb/README.md), [out-of-tree NPU backend guide](https://github.com/google-ai-edge/LiteRT/blob/c66332f44f779162a453d791abd465a11b8fbbdb/litert/BUILD_YOUR_OWN_BACKEND.md), [LiteRT-LM README](https://github.com/google-ai-edge/LiteRT-LM/blob/a06adfc2a74c3d7dc6aa8ed7ab6cdf862610297a/README.md), [NPU execution utility](https://github.com/google-ai-edge/LiteRT-LM/blob/a06adfc2a74c3d7dc6aa8ed7ab6cdf862610297a/runtime/executor/npu/llm_litert_npu_compiled_model_executor_utils.cc).

### A. Keep the projects distinct

LiteRT is a general edge inference runtime with CPU, GPU and accelerator delegates. LiteRT-LM is the separate LLM orchestration and execution layer built on LiteRT. Do not infer LLM support, tokenizer, conversation, speculative decoding or MoE runtime capability from the LiteRT core repository alone.

### B. Out-of-tree accelerator plugin pattern

LiteRT separates model compilation/partitioning from on-device execution using two plugin surfaces:
- a compiler plugin that inspects graph ops/tensors, selects supported subgraphs and produces vendor executable content;
- a dispatch library that creates device contexts, declares buffer requirements, binds buffers/sync fences and executes the compiled subgraphs.

It uses a stable C ABI with versioned, append-only callback tables. Interfaces advertise struct size and version; clients check that a function pointer exists within the supported structure size before calling it. The vendor plugin does not need to link against the LiteRT runtime library directly. Unsupported ops remain in the parent graph for CPU or GPU execution, with buffer and synchronization handoff at partition boundaries.

Transferable principles:
- capability detection must be explicit and model/operator-specific;
- accelerator-specific compilation should be isolated from runtime dispatch;
- ABI versions and optional function tables must fail safely;
- each delegated subgraph needs clear input/output buffer and fence ownership;
- unsupported operations should take a tested fallback rather than partially executing;
- do not make the application depend on vendor headers across the whole codebase.

This could inform a future mobile backend boundary, but the current project should not add LiteRT as a dependency to its NASM inference path.

### C. LiteRT-LM and NPU metadata

LiteRT-LM's current source describes NPU executor metadata in the model bundle, with several hand-written NPU paths disabled unless enabled by bundle metadata or runtime flags. This is a useful fail-closed approach: NPU-specific greedy sampling, masking, cache updates and PLE acceleration should not be assumed valid for every model/device.

The code includes Qualcomm LiteRT option headers, but that alone is not proof that a particular Snapdragon handset or all model ops are supported. For the user's Snapdragon 6 Gen 3 / SM6475 target, verify the exact SoC, QNN SDK, Android driver, available accelerator backend, operator coverage, supported tensor formats, memory sharing and end-to-end model path. Treat CPU ARM64 as the initial baseline. LiteRT-LM can be an external comparison harness, not a substitute for native llm.asm portability work.

## 6. Cross-project ideas to carry into the architecture

| Concept | Useful pattern | Main failure mode to prevent | Owner / overlap |
|---|---|---|---|
| Paged or block KV | Logical positions map to bounded physical blocks with explicit leases | Use-after-free, prefix aliasing, stale block table | Future serving work; do not collide with active P3 |
| Expert cache and CPU share | Separate expert placement, route decisions, transfer and compute completion | CPU/GPU result mixed across wrong visit, stale lease, route-order drift | P3.8/P3.10/P3.13 owns implementation |
| Direct-I/O staging | Bounded pinned ring; overlap read, upload and compute | Unbounded pinning, cache pollution, hidden I/O wait, wrong buffer lifetime | P3.13 owns implementation |
| Adaptive placement | Profile prior plus decayed live counters, bounded promotion and hysteresis | Copy thrash, nondeterministic route scheduling, no capacity reserve | P3 owns policy |
| DFlash/DSpark | Explicit draft family, model metadata, target-state injection, acceptance/rollback contract | Confused algorithm IDs, incorrect probability or state mutation | PR #1/#2 and speculative roadmap own research/implementation |
| Kernel search | Prototype candidate schedules then validate against a reference and hardware resource model | Promote local microbenchmark winner that fails integrated workload | Separate future kernel-tuning phase |
| NPU delegation | Compile supported partitions, explicit C ABI dispatch, fallback for unsupported ops | Assuming delegate coverage from the SoC brand or one successful op | P6 mobile feasibility track |
| Quantized artifact schema | Per-tensor type/scale/rounding and consumer role metadata | Parser success mistaken for model execution support | Existing model format / runtime work |

## 7. Additional high-value references

These projects are already present in the broader repository reference ledger and should be considered when U4 reaches each subsystem:

- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): attention, sampling, MoE and serving kernels; inspect tile layouts and memory scheduling, then independently implement PTX only when relevant.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention): IO-aware attention, online softmax, split-KV and work partitioning.
- [CUTLASS](https://github.com/NVIDIA/cutlass): tiled GEMM/MMA, layouts, pipeline stages and Blackwell-specific kernels; algorithmic reference rather than runtime dependency.
- [SGLang](https://github.com/sgl-project/sglang): radix/prefix cache, request scheduling, structured outputs and speculative decoding.
- [Marlin](https://github.com/IST-DASLab/marlin): low-bit weight-only GEMM and memory movement.
- [AWQ](https://github.com/mit-han-lab/llm-awq), [GSQ](https://github.com/ISTA-DASLab/GSQ) and [RCO](https://github.com/ISTA-DASLab/RCO): quantization calibration and exact-budget mixed-precision allocation.
- [MLC LLM](https://github.com/mlc-ai/mlc-llm) and [ExecuTorch](https://github.com/pytorch/executorch): Android/mobile model compilation and accelerator delegate coverage.

These are research candidates, not committed dependencies. Every study must pin the exact revision and decide whether it contributes a transferable algorithm, a validation oracle, a tool or no value.

## 8. Required output from the parallel research agent

For each project/subsystem:
1. pin repository, commit, license and exact files;
2. state the problem the original algorithm solves;
3. document data structures, state transitions, complexity and hardware assumptions;
4. separate algorithmic idea from framework-specific implementation detail;
5. identify which llm.asm phase already owns the area;
6. explain what can be independently prototyped without modifying production code;
7. provide a numerical or performance validation protocol;
8. recommend keep, adapt, prototype, defer or reject.

The output is a decision-quality reference library. A code port is not implied by completing the research.
