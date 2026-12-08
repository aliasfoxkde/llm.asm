# Single-agent session optimization workstream

**Purpose:** make one long-lived, tool-using agent fast, predictable, resumable and efficient without multiplying model processes or introducing unnecessary serving infrastructure.

This workstream defines and prototypes an explicit single-session coordinator around the existing inference engine. It focuses on sequential agent turns, safe grouping of related tool outputs, incremental prompt construction, KV-prefix continuity, bounded context, checkpoint/restore and performance evidence.

## Start here

| Document | Purpose |
|---|---|
| [Current implementation audit](audits/2026-12-08-single-session-state-audit.md) | Existing server, engine, KV cache, Responses API and concrete inefficiencies |
| [Session contract](design/2026-12-08-single-agent-session-contract.md) | Normative state, ordering, concurrency, tool-batch and cache invariants |
| [Request coalescing semantics](design/2026-12-08-request-coalescing-semantics.md) | What can and cannot be combined into one model continuation |
| [Implementation and performance roadmap](planning/2026-12-08-single-agent-session-roadmap.md) | Phases, gates, architecture, benchmarks and eventual integration |
| [Atomic task register](tasks/phase-sa-single-agent-session.md) | SA0–SA8 checklists and acceptance conditions |
| [Parallel-agent handoff](handoffs/2026-12-08-single-agent-session-handoff.md) | Copy/paste instructions and no-overlap boundaries |
| [Source lock](source-lock.json) | Exact source revisions and audit identities |

## Goal

The target is one primary agent session used by Platform-Architecture to manage projects, applications and infrastructure through tools. The inference process should remain loaded, one session should own the conversational/KV state, and related tool results should be delivered together as one ordered continuation where semantically valid.

The target is not a multi-agent swarm, general-purpose multi-tenant server or continuous-batching project. Parallel tool execution can happen outside the model; model generation remains serialized within the primary session.

## Workstream ownership

This branch owns:
- a pure, testable single-session state machine and queue/coordinator;
- ordered append-only session events and response/revision identity;
- idempotency and duplicate-request handling;
- safe grouping of multiple tool results from the same assistant tool-call turn;
- prompt/token segment ledger and exact tokenization-equivalence tests;
- session snapshot manifest and restore contract layered over the existing KV snapshot protocol;
- explicit working-context budgets and measured speed profiles;
- offline and CPU-backed tests, benchmark manifests, and a narrow adapter contract for future server integration.

This branch does not own:
- the Inkling model loader, graph, recurrent-state implementation or general model runtime (P7);
- memory-region/expert-residency, pinned staging, GPU cache or multi-GPU execution (P3);
- generic Makefile/CI/validation-helper refactors (P8);
- DFlash2, DSpark, MTP or a speculative decoding implementation;
- application/tool implementations inside Platform-Architecture;
- multi-user scheduling, continuous batching, multi-model routing or agent swarms.

## Implementation boundary

Until P7/P8 integration ownership is reconciled, production edits to existing files are prohibited. The parallel agent should implement the coordinator in new, standalone files under:
- scripts/session/
- scripts/test_session_*.py
- docs/sessions/**

Do not edit scripts/server.py, 01-qwen3-inference/serve.asm, 01-qwen3-inference/main.asm, gpu.asm, shared/**, Makefile, global docs indexes or P0/P1/P2/P3/P7/P8 task files. Build a narrow adapter interface that can later wrap the existing App / Engine boundary without copying or forking the inference implementation.

An owner-approved follow-on integration task can wire the stable session module into the HTTP server after code ownership and P7/P8 overlap are reviewed.

## Status discipline

- A pure state-machine test is not engine integration.
- A token-ledger equivalence test is not proof of lower prefill cost.
- KV SAVE/LOAD is not a complete session checkpoint until transcript, prompt metadata and model/tokenizer identity are committed atomically with it.
- A reduced context budget is not evidence of better agent quality or lower end-to-end latency until measured on the target workload.
- Do not claim speculative-decoding savings in the current serving path: the existing Qwen3 server/engine does not expose a draft-model/speculation path. Establish a non-speculative baseline first.

## Completion definition

A single agent session can process sequential user turns and tool cycles with:
- deterministic ordering and no duplicate commits;
- one active generation at a time;
- safe, atomic multi-tool-result continuations;
- exact prompt/token equivalence with the existing full-render path;
- measured KV-prefix reuse and reduced repeated request/tokenization overhead;
- complete session checkpoint/restore or a clear, safe cold-start fallback;
- bounded context and memory behavior;
- tests for concurrency, retries, disconnects, cancellation, branching and failure;
- a benchmark report demonstrating whether each optimization improves the actual single-agent workload without degrading task success or tool correctness.
