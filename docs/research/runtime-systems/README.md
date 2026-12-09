# Runtime systems, Vulkan and inference research

**Snapshot:** 2026-12-08. Exact inspected revisions are recorded in source-lock.json.  
**Status:** research and planning only. No external runtime code is copied or ported.

## Executive decision

Keep the existing CUDA Driver API + hand-written PTX backend as the primary NVIDIA execution path. Do not replace it with a general-purpose runtime, PagedAttention, Vulkan, or a wholesale plugin framework.

The highest-value path is:

1. Reconcile and integrate the single-agent session prototype behind a narrow adapter; keep the existing engine as the sole authority for KV state.
2. Establish a reproducible baseline that separates request rendering, tokenization, IPC, prefix reuse, prefill, decode, KV bytes and end-to-end agent execution.
3. Add explicit operator/architecture capability records and explainable fallback selection without prematurely adding a generic dynamic plugin loader.
4. Investigate contiguous CUDA virtual-memory-backed KV growth before paged/non-contiguous attention. This is more compatible with the current dense contiguous attention address model.
5. Validate the TriAttention reference against upstream before GPU integration. Retention, quantization, sparse reads, residency and speculation must remain independently testable.
6. Treat DFlash2 as a separate opt-in draft/verify subsystem. First establish a target-only baseline, then fixed-depth experiments with exact target verification, then adaptive scheduling.
7. Treat Vulkan as a later optional backend feasibility project. It is a portability route for AMD/Intel/Android, not an assumed speed upgrade for RTX 5060 Ti or V100.

This pack extracts architecture principles from the systems and papers listed here. It must not vendor, copy, merge or relicense code from Radiance, llama.cpp, vLLM, SGLang, TensorRT-LLM, LiteRT, FlashInfer or research repositories.

## Current llm.asm boundary

The inspected base is branch **planning/inkling-cpu-quant-hybrid-autotune**, commit **f7e0257800df47a6f43b1a7cf95e103cb0179664**.

- The host is NASM and uses the CUDA Driver API; GPU computation is handwritten PTX. The normal target is CC8.0+; Volta is a separate limited build.
- Dense Qwen3 attention addresses KV through contiguous position-indexed rows. The serve process computes a longest common token prefix (LCP), prefills the suffix and updates a dense cached-token ledger.
- ASKV snapshots preserve a dense token prefix and its KV rows. They are engine snapshots, not complete conversation/session checkpoints.
- The Python server owns an engine pool. Each engine handles one request at a time; pool selection uses LCP similarity, not a first-class session owner or FIFO session actor.
- Prompt construction and tokenization currently process the full rendered conversation per request; full prompt token IDs are sent even when KV prefix rows are reused.
- The current server/engine path does not expose target/draft speculative decoding.

These are integration constraints. They must not be bypassed by a second session/KV owner or unreviewed production edits. The open [single-agent session PR #5](https://github.com/aliasfoxkde/llm.asm/pull/5) contains the separate coordinator prototype; its SA7/SA8 integration remains gated.

## Contents

- runtime-landscape.md — runtime families, transferable patterns and non-goals.
- papers.md — curated arXiv and systems-paper pass with scope limitations.
- vulkan-backend-feasibility.md — an optional portability decision.
- integration-architecture.md — fit with NASM/PTX, session state and KV management.
- roadmap.md — dependency-ordered implementation sequence.
- tasks/phase-rs-runtime-research.md — atomic RS0–RS9 tasks and acceptance evidence.
- handoffs/2026-12-08-runtime-systems-handoff.md — copy/paste implementation boundaries.
- source-lock.json — exact repository revisions, file blobs and paper identifiers.

## Design principles

- Correctness precedes speed. Each approximation has an explicit accuracy class, reference path and quality gate.
- One authoritative owner per mutable state. Session transcript, engine token boundary and KV rows must commit or recover together.
- Separate logical identity from physical location. Absolute model position, logical KV entry, KV slot and GPU residency are distinct.
- Capability before dispatch. Each kernel declares architecture, dtype, quantization, shape, scratch and synchronization requirements.
- No hidden performance policy. Selection, fallback, queue wait, cache hits, allocator growth and verification cost are observable.
- Measure end-to-end. Kernel speed is not agent speed.
- Prefer small abstractions. Do not build a generic plugin ABI before two implemented backends require it.
- Pin revisions, artifacts and hardware; preserve raw benchmark manifests. Paper speedups are not local measurements.

## Status discipline

This is documentation and research planning only. No local GPU benchmark, Vulkan build, model evaluation, NASM/PTX change, DFlash2 implementation or TriAttention runtime integration was performed for this branch.
