# Parallel-agent handoff — single-agent session optimization

**Repository:** aliasfoxkde/llm.asm  
**Target branch:** planning/single-agent-session-optimization-2026-12  
**Base:** planning/inkling-cpu-quant-hybrid-autotune  
**Base commit:** d18f9a2847fc3d92e2858ea35ba22a94509490cf  
**Draft PR:** to be linked after branch review

## Mission

Build and validate a reliable, low-overhead session coordinator for one primary tool-using agent. The agent's model process stays loaded; one logical session owns its transcript and KV state; one generation mutates the session at a time; multiple results from the same assistant tool-call turn can be appended atomically and followed by one model continuation.

This is not multi-agent orchestration. Tool execution may be parallel in Platform-Architecture, but model generation is serialized.

## Why this matters

The current Qwen3 serving path already reuses engine KV prefixes, but it has no explicit session owner/revision. It rebuilds and tokenizes the full prompt each request, stores full conversation history per response ID, uses an engine pool rather than session affinity, and exposes KV snapshots without a matching conversation manifest.

Your work should formalize the session boundary and optimize the path without destabilizing the existing engine or P7 runtime work.

## Mandatory starting steps

1. Read docs/sessions/README.md.
2. Read the audit, session contract, coalescing semantics, roadmap and full SA task checklist.
3. Read docs/PRACTICES.md, docs/instructions/AGENT.md and docs/instructions/AI-WORKFLOW.md.
4. Refresh the current active implementation branch, P3 checklist and PR #3 P7/P8 ownership.
5. Confirm the worktree is dedicated to this branch; do not switch the active agent's checkout.
6. Start with SA0, then SA1 and SA2. Do not begin with performance tuning or engine protocol changes.

## Allowed implementation surface

Only:
- scripts/session/**
- scripts/test_session_*.py
- docs/sessions/**

The implementation must be standalone and testable with fake engines before any production adapter exists.

## Explicit no-touch list

Do not edit or reformat:
- scripts/server.py;
- 01-qwen3-inference/serve.asm, main.asm, gpu.asm or any production NASM/PTX;
- shared/**, Makefile or existing model loaders;
- .github/workflows/** or global test/CI orchestration;
- docs/README.md, docs/TASKS.md, docs/ROADMAP.md, docs/FEATURES.md, docs/PRACTICES.md;
- docs/tasks/phase-0*, phase-1*, phase-2*, phase-3*, phase-7*, phase-8*;
- P3 memory/expert residency implementations or task files;
- P7 Inkling runtime and P8 engineering-quality implementation;
- any existing open PR branch or another agent's worktree.

If integration requires one of these paths, write a small proposal and wait for explicit owner approval. Do not create a conflicting replacement.

## Required technical behavior

- One SessionState owns immutable model/tokenizer/template/tool identity, transcript head, revision and engine boundary.
- At most one generation can mutate that session.
- FIFO queue, expected revision and idempotency prevent out-of-order and duplicate turns.
- Tool batches are validated against pending assistant call IDs and committed in original call order.
- Multiple tool outputs from one assistant turn cause one continuation, not one generation per output.
- Separate user turns are never silently merged.
- Transcript storage is append-only or otherwise avoids storing a full cumulative conversation copy for every response.
- Incremental prompt segmentation must be exactly equal to the current canonical full prompt tokenization; uncertain cases fall back to full render/tokenize.
- A full session checkpoint binds transcript and manifest to the existing KV snapshot; mismatches cold-start safely.
- Context budgets are explicit, exact-token-counted and never silently truncate active state.
- The initial fast profile uses one engine and no speculative path. Keep reasoning, sampling and context choices reversible and evidence-based.

## Important corrections

- The existing server's --engines 1 already gives one persistent engine/KV cache, but does not create a named session.
- The current line protocol reuses KV prefix after receiving full prompt IDs. Incremental tokenization and smaller pipe payloads are separate optimizations; measure both.
- Existing Responses requests can already include multiple tool outputs. Your task is to formalize atomic collection/order and ensure the next generation happens once.
- The current server/serve path does not expose speculative decoding. Do not claim to remove draft overhead that does not exist.
- Smaller --ctx reduces engine capacity/KV memory, but session context compaction and agent-quality preservation are separate problems.
- Existing ASKV SAVE/LOAD is an engine KV snapshot, not a full session checkpoint.

## Execution order

1. SA0.1–SA0.3: refresh ownership and freeze contract.
2. SA1.1–SA1.5: implement pure session model and fake adapter tests.
3. SA2.1–SA2.5: queue, idempotency, revision and failure/cancel behavior.
4. SA3.1–SA3.6: append-only transcript and exact token ledger.
5. SA4.1–SA4.5: atomic tool-batch append.
6. SA5.1–SA5.5: session manifest/checkpoint specification and tests; engine integration stays gated.
7. SA6.1–SA6.6: context accounting and profiles.
8. SA7 only after P7/P8 ownership is reconciled and explicitly approved.

## Validation rules

- Begin with hardware-free deterministic tests and fake engines.
- Use a small existing CPU model only when a test specifically needs engine protocol behavior.
- No GPU benchmark or T5500 workload is required for the core session work.
- Performance measurements must compare the same model, tokenizer, tools, context, prompt trace, output cap and sampling configuration.
- Preserve the existing full prompt/tokenization and legacy server path as correctness oracles.
- Every optimization report must include raw measurements, task success and tool-call correctness, not only tok/s.
- Keep experimental defaults off until repeated matched tests demonstrate benefit.

## Completion report

For each SA task, record:
- task ID and commit SHA;
- files added/changed;
- exact commands and test output;
- schema/protocol versions;
- trace/model/tokenizer identities where used;
- state-machine and concurrency coverage;
- baseline versus variant measurements;
- known failure modes and P7/P8 integration requirements;
- next atomic task.

Commit one logical change per commit. Do not broaden scope to multi-session batching, speculative decoding, model-runtime implementation or Platform-Architecture tool execution.
