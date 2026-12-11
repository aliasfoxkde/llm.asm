# Current single-session and request-coalescing implementation audit

**Date:** 2026-12-08  
**Repository:** aliasfoxkde/llm.asm  
**Audit branch:** planning/single-agent-session-optimization-2026-12  
**Base commit:** d18f9a2847fc3d92e2858ea35ba22a94509490cf  
**Review type:** source and design audit; no local runtime or benchmark was executed

## Executive assessment

The existing engine already has a useful foundation for a single long-running conversation:

- the model remains loaded inside a persistent serve process;
- the engine retains a KV cache and token-ID prefix between requests;
- the server selects the engine with the longest common prefix to the next prompt;
- with the default one-engine configuration, requests share one process and one KV cache serially;
- the Responses API supports response chaining through previous_response_id;
- multiple tool outputs can already be included in one Responses input and are rendered as consecutive tool messages.

However, this is **prefix-cache reuse, not a first-class session implementation**. Conversation identity, HTTP request ordering, response history, tokenization, engine KV state and checkpoint state are held by different pieces of code. There is no explicit session owner or revision. There is also avoidable repeated prompt construction and duplicated conversation history.

The proposed optimization should first formalize and test one session around this baseline. It should not begin by adding more engines, continuous batching, speculative decoding or a generic multi-session scheduler.

## Source snapshot

| Source | Revision / identity | Relevant behavior |
|---|---|---|
| Active implementation branch | d18f9a2847fc3d92e2858ea35ba22a94509490cf | Current base for this planning branch |
| scripts/server.py | blob 7d77b343405cf3dbeb7197bf3dd1baec70f326cd | Python HTTP server, engine pool, conversation rendering and Responses history |
| 01-qwen3-inference/serve.asm | blob 172810e16438af602ea12e1d66f3cf79fc4a0f52 | Persistent engine line protocol, KV prefix cache and SAVE/LOAD |
| P3 checklist | blob 24fdf9cfa32b2b53e1e9c3512d9911ffec0ae6f7 | Shared memory/expert-residency owner; not this workstream |
| P7 checklist (proposed follow-on) | PR #3, planning/post-p1-runtime-integration-quality-2026-12 | Inkling runtime/model state and entrypoint work |
| P8 checklist (proposed follow-on) | PR #3, planning/post-p1-runtime-integration-quality-2026-12 | Generic test/CI/build maintainability |

The active branch is 856 commits ahead of main and zero behind at the captured comparison. PR #3 is a follow-on planning branch based on an older active checkpoint, so its task ownership must be reconciled before integration.

## Existing request and engine path

### Engine lifetime and concurrency

- Each Python Engine owns one long-lived subprocess started with the selected model, context and thread count.
- Engine is explicitly not thread-safe; Pool hands it to one request at a time.
- Pool starts N Engine processes. Each process owns a separate model/KV context, so increasing --engines can duplicate model memory and KV allocation.
- Pool.acquire waits on a Condition until an engine is free, then selects the free engine with the longest common prefix between its cached token IDs and the incoming prompt IDs.
- The current Condition/free-list logic does not provide a documented FIFO ordering or a per-conversation lock.
- The default is --engines 1. For one agent and one model, this is the appropriate baseline; N>1 is not needed to get one persistent session and may spend memory on duplicate engines.

### KV-prefix behavior

- Engine.generate sends a G request containing the full prompt token-ID list.
- The assembly serve process compares that prompt against its cached token IDs and reuses the matching prefix; only the suffix needs new prefill.
- On E, the Python Engine updates its cached token-ID mirror to the prompt plus the generated tokens known to have valid KV state. The final sampled token is not necessarily part of the cached KV boundary; the exact boundary must remain defined by the engine protocol and regression tests.
- When the consumer abandons generation before an E/X completion, Engine restarts the subprocess rather than returning an engine containing unread output or partially advanced state.
- This is a sound fail-closed baseline, but the cache is selected by prefix length rather than explicit session ownership.

### Prompt construction and tokenization

- App.prepare_chat renders the complete message history, tool schemas and Qwen3 template for each request.
- The resulting complete prompt string is tokenized from the beginning for every request.
- The full prompt IDs are sent through the line protocol even when most IDs already match the engine's KV prefix.
- The engine's KV reuse avoids recomputing matching model positions, but it does not avoid Python's full render/tokenize work or the full token-ID IPC payload.
- Tool definitions are rendered into the system preamble. Their order and content affect prefix stability.
- A future incremental token ledger must prove that segment-wise tokenization is exactly equal to the existing full-render/full-tokenize path. Do not assume tokenizer output is compositional across arbitrary text boundaries.

### Responses API history

- POST /v1/responses accepts previous_response_id, loads the prior stored conversation, appends new input items and runs the shared chat path.
- The in-memory OrderedDict maps each response ID to a response object and its conversation.
- On continuation, the prior conversation is JSON round-tripped into a new mutable copy.
- On completion, a new response record stores the entire accumulated conversation plus the new assistant turn.
- This duplicates increasingly long histories across response IDs. For a long-lived session with many turns, history storage and copying can grow approximately quadratically in total transcript length.
- max-stored-responses bounds the number of response records, but each record can contain a large cumulative conversation.
- previous_response_id supports a response chain, but there is no separate first-class session_id, session revision, explicit current head or idempotency key.
- instructions are excluded from the saved conversation in responses_to_chat; callers must resend them on continuation or risk changing the effective system context.
- store=false prevents creating a response record for future previous_response_id lookup.

### Tool result grouping

- Responses input can contain multiple function_call_output items.
- Those become consecutive tool-role messages.
- render_chat groups consecutive tool messages into one tool-response section.
- Therefore, a model continuation can already receive several completed tool results in one request. The missing piece is an explicit, validated coordinator transaction that waits for related tool outputs, orders them consistently and commits them together.
- Parallel tool execution belongs in the external agent/platform layer. llm.asm should receive the completed result set as one continuation transaction; it should not launch multiple model generations for each tool result.

### KV snapshots versus session snapshots

- The assembly protocol exposes SAVE and LOAD.
- The existing ASKV snapshot stores engine cache token IDs and K/V data plus model/shape/KV-format identity and a checksum.
- It does not store the full conversation transcript, session ID, response chain, instructions, tool registry, tokenizer fingerprint, template version, request revision or pending tool-call state.
- A KV snapshot is therefore only one component of a complete session checkpoint. Restoring it without matching session metadata could associate valid KV with the wrong conversation.

## Current low-overhead controls and limitations

- --ctx fixes the engine's maximum sequence capacity at process startup. A smaller capacity can reduce KV allocation, but it does not itself compact prompts or preserve important agent state.
- App.run caps max output tokens to the remaining context.
- The current server defaults temperature 0.7 and top_p 0.8 for ordinary requests unless request parameters override them.
- Qwen3 thinking is disabled by default in the regular chat path; Responses reasoning effort controls whether it is enabled.
- logprobs are optional and should remain off for the fast agent profile.
- The current serving path does not expose a speculative draft model or speculative-decoding switch. There is no existing draft overhead in this path to remove. Any future speculative implementation should be opt-in and justified by a matched single-agent benchmark.

## Concrete findings and priorities

| Priority | Finding | Impact | Planned response |
|---|---|---|---|
| Critical | No explicit per-session owner/revision; KV and transcript state are independent. | Races, stale continuation, wrong parent, cache mismatch | Define Session, Turn, Request and EngineLease contracts |
| Critical | One Engine is serialized by a non-FIFO pool, but not by a session actor. | Request order and fairness are unspecified | Add per-session FIFO coordinator and single active generation invariant |
| High | Complete transcript is rendered/tokenized each turn. | Repeated CPU work for long sessions | Implement exact token segment ledger and stable-prefix reuse |
| High | Full conversation is copied/stored for each Responses ID. | Cumulative history memory and copy amplification | Replace with append-only transcript/event storage and lightweight response index in the isolated module |
| High | Full token-ID prompt is sent on every generation. | IPC/parse overhead grows with transcript length | Benchmark optional append-suffix protocol after token ledger is proven |
| High | Tool result grouping is implicit and not validated as a batch transaction. | Multiple tool results can be submitted in separate LLM continuations | Define atomic tool-result batch with stable call order and duplicate/missing-output checks |
| High | KV snapshots are not complete conversation checkpoints. | Inconsistent resume or silent cold/partial state | Add an atomic session manifest layered over the existing ASKV snapshot |
| Medium | Context capacity and actual working-context policy are conflated. | Too much reserved KV or uncontrolled long prompt | Separate engine hard capacity from per-session soft budget and explicit compaction |
| Medium | No single-agent speed profile. | Defaults may spend tokens on unnecessary reasoning, sampling and diagnostics | Add named, reversible profiles and benchmark quality/latency trade-offs |
| Medium | Branching, retries, idempotency and client disconnect semantics are not a single documented contract. | Duplicate tool results, stale commits or lost partial generations | Define revision checks, idempotency and cancellation policy |

## Existing work to reuse, not duplicate

- P3 already defines leases, generation identities and safe movement for memory/experts. This branch must not create another GPU-memory ownership system.
- P7 owns the Inkling model runtime, recurrent state, model cache mutation, tokenizer and supported model entrypoint. This branch defines session orchestration above a model executor and must not implement the model runtime.
- P8 owns generic regression/CI/build modularization. This branch adds focused session tests and reports but does not restructure global CI/Make targets.
- Existing P1 evidence and the Qwen3 server path remain the correctness baseline.
- Existing SAVE/LOAD remains the engine-level KV primitive; the session module adds metadata and coordinated restore semantics around it.

## Audit limitations

This is a remote code/document review. No local server, model, process, CPU benchmark, GPU context, KV snapshot or API concurrency test was run. O(n²) history duplication is a source-level complexity observation, not a measured memory benchmark. Prompt-tokenization and IPC overhead are hypotheses to quantify with the proposed metrics.
