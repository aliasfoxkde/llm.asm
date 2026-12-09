# Agent handoff — runtime systems, Vulkan and arXiv research

**Repository:** aliasfoxkde/llm.asm  
**Branch:** research/runtime-systems-vulkan-arxiv-2026-12  
**Draft PR:** [#7](https://github.com/aliasfoxkde/llm.asm/pull/7)  
**Base:** planning/inkling-cpu-quant-hybrid-autotune  
**Base commit:** f7e0257800df47a6f43b1a7cf95e103cb0179664  
**Scope:** research extraction, architecture and atomic implementation planning. Do not port code from reference projects.

## Mission

Improve the design and future implementation plan for a fast, reliable, long-lived single-agent runtime. Compare runtimes and arXiv work; map ideas onto the existing NASM host, CUDA Driver API and hand-written PTX; define tasks, compatibility checks and validation gates.

This is not authorization to implement every candidate. Start with correctness, ownership and observability.

## Required reading

1. docs/research/runtime-systems/README.md
2. runtime-landscape.md, papers.md, vulkan-backend-feasibility.md, integration-architecture.md and roadmap.md
3. tasks/phase-rs-runtime-research.md
4. docs/PRACTICES.md, docs/FEATURES.md, docs/ROADMAP.md and docs/TASKS.md
5. [Session README](https://github.com/aliasfoxkde/llm.asm/blob/4541332ac19f6a23dd7ccede8dd396d55352e2d0/docs/sessions/README.md), [session contract](https://github.com/aliasfoxkde/llm.asm/blob/4541332ac19f6a23dd7ccede8dd396d55352e2d0/docs/sessions/design/2026-12-08-single-agent-session-contract.md), SA checklist and [PR #5](https://github.com/aliasfoxkde/llm.asm/pull/5) handoff
6. [PR #6](https://github.com/aliasfoxkde/llm.asm/pull/6) TriAttention task/handoff on its branch
7. Existing DFlash2/adapter and P7/P8 plans linked from this pack
8. docs/research/runtime-systems/source-lock.json

## Start sequence

1. Refresh active inference branch and PR #5/PR #6/P7/P8 status. The pinned base is a source snapshot, not permission to discard newer commits.
2. Resolve file ownership for scripts/server.py, serve.asm, main.asm, gpu.asm, shared/**, Makefile, session modules and global docs.
3. Start with RS0 then RS1. Do not change the engine until baseline evidence shows the bottleneck.
4. Design RS2 capability records and tests before dispatch changes.
5. Only then prototype RS3 VMM in a separate worktree/branch. Do not modify production allocation until safety/parity tests pass.
6. Reconcile session work under RS4. Do not duplicate coordinator or KV ownership.
7. Attempt DFlash2 only after RS4 with an exact compatible target/draft pair. Fixed-depth evidence precedes adaptive depth.
8. TriAttention must pass RS7.1 upstream formula parity before calibration or GPU integration.
9. Vulkan remains a separate optional feasibility spike and needs an actual non-NVIDIA target.

## No-touch list until task-specific approval

- scripts/server.py
- 01-qwen3-inference/serve.asm
- main.asm, gpu.asm and generated PTX includes
- shared/**
- Makefile, CI/workflow and global runtime orchestration
- session branch modules until PR #5 is reconciled
- TriAttention branch modules until PR #6 scorer gaps/ownership are reviewed
- P3 memory/expert-residency implementation
- P7 model runtime and P8 engineering-quality implementation
- unrelated model loaders, quantizers, adapter code and benchmark harnesses

If a task needs one of these paths, first write a compact design proposal with file list, dependencies, test matrix and merge order. Never edit around another active agent.

## Non-negotiable design rules

- Do not copy, merge, vendor or translate Radiance code. Use source-backed architectural observations only.
- Do not add HIP/AQL or assume Vulkan API availability implies shader-feature support.
- Keep CUDA/PTX primary for validated NVIDIA targets.
- Preserve CPU and CUDA/PTX reference paths.
- Do not mix observability work with model math or cache semantics changes.
- Keep absolute token position, logical KV entry, KV slot and physical residency distinct.
- Keep KV quantization, eviction, sparse page reads, residency and speculation independently testable.
- One session owns one authoritative engine/KV state. Failed requests cannot leave ambiguous state.
- Exact target verification is mandatory. Confidence-only draft acceptance is forbidden.
- No default-on optimization without repeated matched performance and quality evidence.
- Every fallback and capability rejection has a stable diagnostic reason.
- Prompt contents, credentials and tool payloads are not ordinary log fields.

## Benchmark discipline

Follow docs/PRACTICES.md. One heavy GPU workload at a time under the established device UUID and GPU lock. Match model, tokenizer, adapter, prompt, seed, context, sampler and output cap. Interleave A/B runs. Report latency distributions, memory, throughput, task success and tool correctness. Synthetic acceptance measures verifier cost only.

## Completion report

For each RS task provide task IDs, branch/commit, changed paths, source/model/tokenizer/draft hashes, compatibility matrix, exact commands/test outputs, raw traces, A/B analysis, memory/synchronization/failure results, quality/tool correctness, open decisions and next atomic task.

Do not mark the full roadmap complete because documents exist. This documentation-only branch includes no runtime code or GPU tests.
