# Runtime landscape and transferable design patterns

**Snapshot:** 2026-12-08. Repository revisions are pinned in source-lock.json.

## Runtime comparison

| System | Design centre | Transferable idea | Boundary for this project |
|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Portable local inference, quantized models, CPU/GPU backends | Per-operation backend support matrix; backend-specific shader build; tested fallback; current DFlash2 reference | C++/ggml architecture and GGUF tensor execution are not reusable components for this NASM/PTX engine. |
| [vLLM](https://github.com/vllm-project/vllm) | High-throughput multi-request serving, paged KV, continuous batching | Explicit KV block manager; separation of allocator, scheduler and attention implementation | Most benefits target concurrency and batching. A single sequential agent does not automatically benefit. Its classic PagedAttention tutorial is marked historical. |
| [SGLang](https://github.com/sgl-project/sglang) | Structured LM programs and multi-call execution | Radix-based prefix reuse; structured output state machines; separation of control flow from execution | A DSL, radix tree and multi-request scheduler are not justified for one session without a measured branching/sharing workload. |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | NVIDIA optimized engine building and serving | Draft/target KV lifecycle, architecture-specialized kernels, strong runtime gates and memory contracts | Its build/config stack is disproportionate to the current handwritten runtime. Extract invariants, not dependencies. |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Composable/JIT attention kernels and KV layouts | Separate attention-kernel concerns from KV allocator/scheduler; specialize by layout and workload | Its C++/CUDA template/JIT stack conflicts with current PTX/NASM kernel ownership. |
| [MLC-LLM](https://github.com/mlc-ai/mlc-llm) | Compiler-driven cross-device runtime | Common model contract with backend-specialized code generation | TVM/compiler and generated-model pipelines are substantial dependencies. |
| [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | Cross-platform on-device orchestration | Session APIs, executor metadata, model bundles, dynamic adapter slots, async ownership | LiteRT bundle and TFLite adapter formats are runtime-specific; do not adopt them wholesale. |
| [Radiance mirror](https://github.com/aliasfoxkde/radiance) | AMD HIP/AQL inference server | Capability declarations, memory planning, logical KV vs physical residency, adaptive draft policy | HIP/AQL transport, AMD kernels and plugin source are not CUDA/PTX/NASM compatible and must not be copied or merged. |

## What to learn from each runtime

### llama.cpp: backend coverage is a tested fact

The upstream [operation support matrix](https://github.com/ggml-org/llama.cpp/blob/d2640767401fd480bd939b18209b460b57a648a4/docs/ops.md) records support per operation and backend, generated from backend operator tests. This is better than a vague “GPU supported” flag.

For llm.asm, use a smaller explicit capability description: operation ID, model family, dimensions/layout, dtype/quantization, compute capability, required PTX feature, memory alignment, scratch requirements, numerical class and fallback. Each route should explain why it was selected or rejected. Do not mirror the upstream API.

The current [speculative guide](https://github.com/ggml-org/llama.cpp/blob/d2640767401fd480bd939b18209b460b57a648a4/docs/speculative.md) includes DFlash2. It is a useful independent reference for conversion, draft-type checks, selector semantics and target verification. It does not prove any draft checkpoint is loadable by llm.asm.

### vLLM: current implementation matters more than a legacy kernel explainer

The current vLLM [PagedAttention design document](https://github.com/vllm-project/vllm/blob/9b5ec8091e2700c7810b726d10bc15e94fc29c7c/docs/design/paged_attention.md) explicitly warns that it is historical: the old CUDA kernel no longer exists, and current attention implementations are backend-specific and use KV-cache-manager block tables.

Transfer the ownership split: allocation policy, scheduling and attention implementation are distinct concerns. Do not transplant a legacy tutorial kernel or assume its data layout remains current.

Paged KV principally addresses capacity, fragmentation, prefix sharing and concurrency. For the initial single-agent profile, contiguous cache with dynamically mapped physical backing may be simpler and faster.

### SGLang: agent flow and inference execution are separate

The [SGLang paper](https://arxiv.org/abs/2312.07104) describes a structured language for multi-call LLM programs and a runtime using RadixAttention for prefix reuse and compressed finite-state machines for constrained decoding.

The relevant principle is separation of agent-level control flow from model execution. llm.asm owns ordered generation/session semantics; Platform-Architecture owns tool execution, parallel I/O and app policy. A new DSL or radix tree should be justified by measured branching or shared-prefix needs.

### TensorRT-LLM and FlashInfer: synchronization is a first-class contract

These systems illustrate that KV layout, draft cache, allocator, attention kernel and graph capture interact through concrete constraints. A future backend contract must state:
- which stream/thread owns each operation;
- when writes are visible to consumers;
- which allocations/pointers remain stable during captured work;
- whether draft and target KV share storage;
- supported cache dtypes and head layouts;
- whether fallback changes numerical behavior.

The inspected llm.asm interface does not expose CUDA Graph execution. Do not add graph machinery before profiling proves launch overhead is a bottleneck.

### LiteRT-LM: adapter identity is part of target identity

LiteRT-LM demonstrates one frozen base plus compatible adapter slots and per-session adapter selection. The transferable idea is identity: the effective target is the base model, adapter stack/order, quantized artifact, tokenizer, template and runtime interpretation.

KV, prefix cache and speculative drafter artifacts must be invalidated when relevant identities change. Dynamic-LoRA support is not in the current runtime and remains separate work.

### Radiance: architecture principles only

The user's GitHub mirror imports the Codeberg working tree at revision d6be929d in commit 1f6ecd73927471037d775d32b5f7ac615e6dd6f4. Reusable observations are capability selection, explicit memory budgets, logical KV identity separated from physical residency, and adaptive speculative depth based on measured costs.

No Radiance source, HIP kernel, AQL queue logic, plugin ABI or implementation file is to be copied or merged. Re-derive every interface around the CUDA Driver API, PTX memory layout and NASM ABI, with local tests.

## Recommended runtime layers

1. **Session/API:** session ID, revisions, FIFO generation ownership, idempotency, ordered tool batches and checkpoint orchestration.
2. **Engine adapter:** narrow bridge to existing App/Engine and persistent serve process.
3. **Model execution:** architecture-specific forward path, model state, sampling and token emission.
4. **Kernel capability/dispatch:** explicit operation and hardware matrix, fallback and reason-coded diagnostics.
5. **Memory/KV manager:** capacity, allocation, cache representation, absolute positions, slot mapping and optional residency.
6. **GPU backend:** CUDA Driver API + PTX now; optional Vulkan only after feasibility decision.
7. **Evidence/diagnostics:** structured traces, build/model/hardware manifests and quality gates.

A dynamic plugin ABI is not necessary for this decomposition. Use static build-time registration or a compact table until a second backend and external extension use case actually exist.
