# Proposed runtime integration architecture

**Status:** design proposal. This document alone does not authorize production changes.

## Current invariants

The active inference base is branch planning/inkling-cpu-quant-hybrid-autotune at commit f7e0257800df47a6f43b1a7cf95e103cb0179664.

1. The persistent NASM serve process owns model weights, runtime tensors and actual GPU KV rows.
2. scripts/server.py owns subprocess orchestration, full prompt construction/tokenization and an engine pool. Each Engine is not thread-safe.
3. The current GPU attention path addresses KV through contiguous position rows. The token cache ledger is a dense prefix.
4. ASKV stores a dense token prefix with corresponding K/V rows. It does not store transcript, instructions, tools or session revisions.
5. No target/draft speculative protocol exists in the inspected runtime.
6. The session core in [PR #5](https://github.com/aliasfoxkde/llm.asm/pull/5) is a standalone Python prototype on a divergent branch; SA7 is the bridge to the real engine and remains gated. [PR #6](https://github.com/aliasfoxkde/llm.asm/pull/6) contains separate TriAttention scorer research and must pass upstream parity before runtime integration.

Do not create a second KV owner or copy cache rows into the session manager. The session layer asks the engine adapter for its authoritative committed KV boundary.

## Target decomposition

### A. Single-session coordinator

Owns logical conversation state:
- session ID and schema version;
- model/tokenizer/template/tool identity;
- monotonically increasing revision and committed transcript head;
- bounded FIFO operation queue and idempotency ledger;
- pending tool calls and ordered tool-result batch;
- working context budget and compaction boundary;
- lifecycle, cancellation and failure state.

Use the normative contract in the [PR #5 session design](https://github.com/aliasfoxkde/llm.asm/blob/4541332ac19f6a23dd7ccede8dd396d55352e2d0/docs/sessions/design/2026-12-08-single-agent-session-contract.md). Keep the coordinator independent of the GPU backend.

### B. Narrow engine adapter

Bridge the existing App/Engine/process:
- submit canonical token IDs and generation parameters;
- obtain prefix-hit and token/decode metrics;
- report exact committed KV token boundary;
- reset after unsafe interruption;
- save/load engine snapshots;
- report model/runtime/KV format/context identity.

Do not duplicate model loading, attention, KV storage or sampler logic. This is SA7 work after PR #5 and P7/P8 ownership are reconciled.

### C. Model and operation capability contract

Start with a small static capability description, not a dynamic shared-object plugin ABI.

Record:
- operation ID and kernel revision;
- model architecture and tensor geometry;
- input/output dtype and quantized weight/KV format;
- head dimensions, Q/KV head counts, tile and alignment;
- minimum/maximum compute capability and required PTX ISA features;
- scratch/workspace size and alignment;
- memory and stream assumptions;
- numerical contract: bit-exact, bounded tolerance or approximation;
- tested fallback route and stable rejection reason.

Select at model load or dispatch-plan construction, not by repeated per-token feature probes. Report chosen operation/kernel IDs and fallback reasons.

### D. Memory and KV state

Track four identities independently:

| Identity | Meaning | Not equivalent to |
|---|---|---|
| Absolute model position | Original token/RoPE position used by model math | KV row number |
| Logical KV entry | Token's K/V identity in session history | GPU physical address |
| KV slot | Current dense/compact index used by attention | Original position |
| Physical residency | GPU/host allocation backing the logical entry | Token identity |

First allocation experiment: compare fixed-capacity KV with contiguous virtual-address reservation and dynamically mapped physical backing using CUDA Driver API VMM functions such as cuMemAddressReserve, cuMemCreate, cuMemMap, cuMemSetAccess, cuMemUnmap and cuMemRelease, subject to actual driver/device support.

This may let current attention retain contiguous pointer arithmetic while backing grows in aligned granules. It still requires allocation-granularity, map lifetime, device access, OOM rollback, asynchronous stream safety and teardown handling. Snapshots must copy logical KV contents and metadata, not serialize process-specific VMM handles as portable state.

Alternatives:
- **Paged KV:** logical blocks plus a page table; useful for concurrent sessions, fragmentation and sharing, but requires block-aware attention indexing.
- **Multi-segment attention:** exact reads from non-contiguous segments; may avoid re-prefill but adds kernel indirection and transfer scheduling.
- **Host staging/streaming:** use only after transfer timing proves it helps. Dense full-history reads per token can make streaming slower than residency.

No allocator change before memory budgets and end-to-end traces exist.

### E. Retention and quantization policies

Keep policy interfaces orthogonal:
- encoding: FP32 / FP16 / INT8 and future asymmetric K/V quantization;
- retention: full, recent-window, TriAttention or another validated selector;
- page reads: dense or query-aware sparse reads;
- residency: all-resident, VMM-grown, host-staged or paged;
- checkpoint: exact snapshot with versioned identity and integrity.

Combine configurations only after isolated gates. TriAttention PR #6 remains an independent research dependency; this branch neither copies nor replaces it.

### F. Speculative proposal and verification

Add only after target-only single-agent execution is integrated and stable.

Required logical interfaces:
- target feature-tap contract tied to exact target layer/normalization/quantization;
- drafter identity tied to target, tokenizer, adapter stack and training configuration;
- block proposal interface with candidate IDs and per-position scores;
- candidate selector interface;
- exact target verification and accepted-prefix/rollback result;
- sampler/distribution contract for greedy and probabilistic modes;
- KV commit/rollback boundary and diagnostic trace.

DFlash2 is the first opt-in experiment because block drafting is GPU-oriented. EAGLE-3/MTP/DSpark are not drop-in substitutes. The target stays authoritative. No lenient or confidence-only acceptance.

Start with one fixed draft length and one compatible model/draft pair. Measure draft, selector, verifier, synchronization and KV work. Adaptive depth is a second-stage optimization only if fixed-depth data reveals stable predictive signals.

## Session and speculation invariants

- One session owns one engine lease.
- Tools may execute concurrently outside llm.asm.
- A complete tool-result batch commits once in original assistant-call order, followed by one continuation.
- Drafting/verification is part of that serialized engine transaction.
- Separate user turns are not merged.
- Cancellation restores a known committed boundary or cold-starts.
- Draft proposals cannot modify target committed KV before verification. Commit only the accepted target prefix; on error return to the prior known-good boundary.

Memory planning must include draft weights, draft KV/state, target feature taps, candidate buffers, verifier logits and rollback scratch.

## Memory budget and diagnostics

At initialization report planned and actual bytes for weights/scales, experts, target KV, draft weights/state, workspaces, graph/pipeline caches if present, host staging and session/checkpoint state.

At runtime record:
- opaque session ID and revision;
- queue wait and generation duration;
- prompt rendering, tokenization and IPC bytes;
- requested tokens, LCP hit, prefilled tokens;
- prefill/decode time and generated target tokens;
- KV capacity, active length and allocator growth;
- selected backend/kernel and fallback reason;
- speculation counts by position and draft/selector/verifier/sync/rollback costs.

Do not log prompt contents, credentials or tool payloads by default. Apply redaction and bounded retention.

## Benchmark and quality contract

Follow docs/PRACTICES.md. In addition:
- interleave A/B on a quiet GPU; one heavy GPU workload at a time;
- capture GPU UUID, driver, compute capability, OS/kernel, NASM/compiler and build flags;
- capture model/tokenizer/adapter/draft hashes, template, context, KV dtype, trace, seed and sampler;
- report median and tail latency, TTFT, ITL/TPOT, render/tokenize, prefill/decode, end-to-end time, memory and throughput;
- include task success, tool correctness, long-reasoning quality and output equivalence;
- synthetic spec acceptance measures verifier cost only; it cannot establish quality;
- retain the full-KV/non-speculative path until optimized paths have repeated evidence.

## Explicit non-goals

- No source copy/merge/vendor from Radiance or other reference runtimes.
- No HIP/AQL backend or general C++ runtime.
- No immediate Vulkan production backend.
- No multi-user scheduler, continuous batching, prefill/decode disaggregation or agent swarm.
- No unvalidated eviction, approximate speculative acceptance or automatic profile selection.
- No production NASM/PTX/server/format changes before a task-specific gate.
