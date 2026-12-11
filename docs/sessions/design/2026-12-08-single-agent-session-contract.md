# Single-agent session contract

**Status:** proposed normative contract for SA implementation  
**Scope:** one logical agent, one model process, one mutable conversational/KV state

## 1. Terminology

| Term | Definition |
|---|---|
| Session | One persistent logical agent conversation with stable model, tokenizer, template, instructions and tool-registry identity |
| Turn | One user input followed by one assistant generation and any associated tool-call/result cycle |
| Request | One HTTP/API operation that creates, reads, appends or generates within a session |
| Event | An immutable ordered transcript item such as user message, assistant message, tool call, tool result or compaction record |
| Tool batch | A validated group of results for tool calls emitted by one assistant turn, committed together before the next model generation |
| Engine lease | Exclusive right to read/advance/reset/save/restore the model process's KV and recurrent state |
| Session revision | Monotonically increasing committed state version; every accepted mutation advances it exactly once |
| Session head | The latest committed event/response revision from which the next turn must continue |

## 2. Core invariants

1. One primary session owns one engine process and one KV cache in single-agent mode.
2. At most one generation may mutate that session's engine state at a time.
3. All state-changing requests are ordered by a session FIFO queue or rejected with a deterministic conflict; they never race on mutable conversation/KV state.
4. Every mutation has an expected parent/revision and an idempotency key. Retries must not append the same user/tool event twice.
5. A successful generation commits the assistant response and KV boundary as one logical result.
6. An interrupted or failed generation must not publish a half-committed transcript or a KV cache whose boundary is unknown. Restore a known checkpoint or restart/reset to a known state.
7. A session's model hash, tokenizer hash, template version, tool-registry fingerprint, KV format and context capacity are immutable for the life of a session unless an explicit reset/migration occurs.
8. Tool outputs are associated with the exact tool-call IDs from the pending assistant turn. Each call ID is fulfilled at most once.
9. Tool results can arrive in any external completion order but are committed in the assistant's declared call order unless the protocol explicitly specifies another deterministic ordering.
10. Separate user turns are never merged merely because they are waiting at the same time.
11. Prompt token reuse must be exactly equivalent to the current canonical full-render/full-tokenize path. Any uncertain boundary triggers full rebuild.
12. Compaction happens only at a committed turn boundary. It cannot discard an active tool call, its outputs, current user request or system/developer instructions.
13. No hidden speculative-decoding work is assumed. Drafting is disabled/absent in the baseline until an explicit implementation is proven faster for the single-agent workload.

## 3. Session identity and creation

A session manifest should contain:
- opaque session ID (random, non-secret);
- schema and protocol versions;
- model artifact identity/hash and architecture ID;
- tokenizer file hash and tokenizer implementation/version;
- chat template ID/version and stable template configuration;
- stable system/developer instruction hash;
- tool registry schema hash and deterministic ordering;
- engine KV format and maximum sequence capacity;
- context working-budget profile;
- committed revision and current response/event head;
- active state: ready, generating, awaiting-tools, checkpointing, restoring, failed or closed;
- timestamps and diagnostic counters.

The prompt itself and tool results may contain secrets. Session IDs are not authentication credentials; access control remains the host application's responsibility.

## 4. State machine

Allowed high-level transitions:

- CREATED -> READY after model/config identity and initial instructions are validated.
- READY -> QUEUED when a valid state-changing request is accepted.
- QUEUED -> GENERATING when it reaches the head of the FIFO and holds the engine lease.
- GENERATING -> AWAITING_TOOLS when a completed assistant response contains tool calls.
- AWAITING_TOOLS -> QUEUED when the complete validated tool-result batch is committed.
- GENERATING -> READY when a normal assistant turn commits.
- READY -> CHECKPOINTING -> READY when transcript and KV are saved atomically.
- READY -> RESTORING -> READY after all checkpoint identities/checksums pass.
- Any state -> FAILED only for an invariant violation or unrecoverable engine failure; a recoverable interruption returns to the last committed revision.
- READY -> CLOSED after an explicit close and clean engine release.

An HTTP subscriber disconnect is not automatically a generation cancellation. Default policy: continue the queued generation to a committed result and make it retrievable by response/session ID. Explicit cancellation is a separate operation with rollback to a known boundary.

## 5. Serialization, revisions and retries

- A state-changing request supplies session_id, expected_revision (or parent_response_id) and idempotency_key.
- A duplicate key with identical request content returns the original operation/result without mutating the session again.
- Reusing a key with different content is a conflict.
- A stale expected_revision never silently overwrites the current head.
- In single-agent mode, new user turns are FIFO. A bounded queue provides backpressure; it must not grow without limit.
- A caller may wait for its queued result or poll by operation ID.
- Read-only status/metrics queries do not acquire the model generation lease.

## 6. Tool-call lifecycle

1. The model commits an assistant turn containing zero or more tool calls.
2. The session enters AWAITING_TOOLS with the exact expected call IDs, names, argument payloads and parent revision.
3. The Platform-Architecture layer may execute independent tools concurrently.
4. Tool outputs are collected externally.
5. One tool-batch append validates:
   - every output refers to a call in the pending turn;
   - no unexpected, duplicate or missing call ID is silently accepted;
   - all expected outputs are present before the continuation is generated (unless an explicit partial-results policy is selected);
   - payloads satisfy size and serialization limits.
6. Results are serialized in the original assistant call order and appended as one transcript transaction.
7. The session returns to QUEUED/READY and performs exactly one continuation generation.

Never create one inference request per tool result. Never merge two separate assistant/user turns into one model input merely to save a request.

## 7. Transcript and response lineage

Use append-only committed events or immutable transcript segments. Each event has:
- sequence number;
- parent revision;
- event kind;
- stable event ID;
- canonical content hash;
- token span once tokenized;
- source metadata (user, assistant, tool name/call ID, compaction);
- committed timestamp.

For the fast linear-session path, retain one mutable head/index and append deltas. Response IDs point to a revision/event head rather than storing a full copy of all prior conversation history. Explicit historical branching can be supported as a slower operation that restores/replays from a checkpoint; it must not rewind the active session implicitly.

## 8. Prompt and token ledger

A token ledger tracks:
- exact canonical message/template segments;
- stable system/instruction/tool-schema prefix fingerprint;
- per-segment content hash and token ID range;
- tokenizer hash/version and chat-template version;
- total prompt token count;
- KV-valid prefix boundary acknowledged by the engine;
- most recent engine generation/revision that established the boundary.

Required behavior:
- The current full-render/full-tokenize path remains the oracle.
- Incremental append is accepted only when segment stitching produces byte-for-byte identical token IDs to the oracle.
- Changes to system instructions, tools, template, tokenizer, model or token-affecting options invalidate the appropriate suffix or the full ledger.
- If the expected engine KV boundary differs from the session ledger, fall back to full prompt replay; never guess.
- A token ledger is metadata, not a substitute for the engine's own K/V contents.

## 9. Context budget and compaction

Separate:
- engine hard context capacity (fixed when the process starts);
- session working budget (the maximum tokens the session intentionally retains);
- reserved generation headroom (minimum budget for the next assistant turn);
- stable system/tool prefix;
- recent uncompressed turns;
- compacted durable memory/retrieval references.

A budget overflow must produce an explicit response or trigger an approved compaction operation. Never silently truncate messages.

Initial implementation should provide exact token accounting, warnings and deterministic retention boundaries. Model-generated summarization is a later opt-in operation because it consumes inference time and can lose task-critical detail. Platform-Architecture should keep durable project/app/infrastructure facts externally and supply only the relevant compact context.

## 10. Checkpoint/restore

A complete checkpoint consists of:
- existing ASKV KV snapshot;
- session manifest;
- append-only transcript/event data through a committed revision;
- token ledger and cached-prefix identity;
- active response/tool-call state (normally no in-flight operation is checkpointable);
- checksums and atomic commit marker.

The manifest must verify model, tokenizer, template, tool registry, context and KV format. If either side fails validation, do not partially restore; start a new empty engine/session or restore the last known-good checkpoint.

## 11. Fast-agent profile

Profiles are explicit and reversible, not hard-coded hidden behavior.

The initial fast profile should:
- use one engine/model process;
- use no speculative draft path unless a later measured optional path wins;
- disable logprobs unless requested;
- default Qwen3 thinking off, with a per-request escalation path;
- use a bounded output token budget;
- use deterministic/low-variance sampling only where it preserves tool correctness and task success;
- keep a small, benchmark-selected working context and externalize durable memory into Platform-Architecture;
- keep tool schemas stable and avoid unnecessary schema changes;
- expose queue, cache, prompt and decode metrics.

Do not equate lower context, disabled reasoning or greedy sampling with equivalent intelligence. The benchmark must evaluate task completion, tool selection, argument correctness and repair rate.

## 12. Compatibility and rollout

- Keep the existing /v1/chat/completions and /v1/responses behavior intact.
- Treat session_id, expected_revision, idempotency_key and tool-batch operations as explicit extensions.
- Existing previous_response_id requests map to a one-request/one-turn compatibility mode.
- Start with one configured engine. If the user changes to multiple engines, session affinity and checkpoint placement require a separate design.
- Keep all new session optimizations behind an explicit mode until parity, failure and workload benchmarks pass.
