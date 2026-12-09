# Request coalescing and single-agent turn semantics

## The central distinction

“Combine requests into one session” can describe several different operations. They must not be conflated.

| Operation | Meaning | Recommended behavior |
|---|---|---|
| Session continuation | Continue the same agent conversation with new information | Yes; reuse the same session/transcript/KV prefix |
| Tool-result coalescing | Commit several outputs from tool calls made by one assistant response, then ask the model once | Yes; primary optimization target |
| Duplicate request coalescing | Two transport retries contain the same idempotency key and payload | Return the same accepted operation/result; do not generate twice |
| Queue serialization | Several same-session requests arrive concurrently | FIFO or explicit conflict; one generation at a time |
| User-turn merging | Combine separate user messages into one model input | No by default; changes turn semantics |
| Assistant-generation batching | Combine separate model generations into a single model forward | Not in initial scope; needs separate sequence/batch semantics |
| Continuous batching across users | Schedule independent sessions together | Explicitly out of scope |
| Multi-agent parallelism | Run several agents and merge their findings | Opposite of the current target |

## The desired Platform-Architecture loop

A typical tool-using agent cycle:

1. Platform-Architecture sends one request to the primary session.
2. The model returns text and possibly several tool calls.
3. Platform-Architecture dispatches independent tools concurrently (for example, repository inspection, infrastructure read-only queries and project metadata lookup).
4. It collects all outputs and validates that they belong to the preceding assistant turn.
5. It appends the complete result set as one atomic tool-batch transaction.
6. It submits one model continuation.
7. The model decides whether more tools are needed or produces the final response.

This gives the agent parallel I/O/tool execution without parallel model sessions. It avoids paying prompt preparation and generation overhead once per tool result.

## Ordering rules

- Preserve the model's original tool-call order when serializing results, even if tools finish in a different order.
- Do not let a late result from a prior turn enter the current turn.
- A partial tool batch is either explicitly allowed by policy or held until complete; never silently treat a missing tool as a successful empty result.
- A tool timeout/failure is represented as a tool result with an explicit error envelope, not by dropping the call.
- A second tool-batch submission for the same call ID is a duplicate and must be rejected or treated idempotently.
- A tool result received after the session has advanced beyond its parent revision is stale and cannot mutate the new head.
- Tool execution itself is outside llm.asm. The session layer validates and sequences results but does not own app, filesystem, shell, GitHub, SSH or infrastructure tools.

## When multiple user messages arrive

A single agent session should not silently concatenate independent user questions. Options:
- queue them in FIFO order as separate turns;
- reject or require caller confirmation when a new turn arrives while another turn is active;
- allow a specifically designated context-update event that is not interpreted as a new user turn.

For the first implementation, use FIFO queueing for the one trusted Platform-Architecture caller, with a small bounded queue and revision checks. Do not implement speculative merging of user messages.

## Request retries and stream disconnects

A client may lose its network connection after the model has already executed a request. Without idempotency, retrying can generate and append a second answer or duplicate tool effects. Each mutation therefore needs a request key, a canonical payload hash and a recorded final status.

Streaming disconnect is a delivery problem, not necessarily an inference-cancellation request:
- Default: let the generation finish and commit, then allow the client to retrieve it.
- Explicit cancel: abort at a safe boundary, discard uncommitted response state, and restore a known KV snapshot or restart/reset the engine.
- Never return a partially advanced engine to the ready queue without reconciling the KV prefix and transcript head.

## Why this can be faster

The principal expected savings are:
- one model process and one KV allocation for one active agent;
- stable system/tool prefix and longer KV-prefix reuse;
- fewer independent prompt/tokenize/generate cycles for several tool results;
- less repeated full-history JSON copying;
- potentially incremental prompt tokenization and smaller token-ID IPC payloads;
- fewer repeated reasoning/sampling/tool-roundtrip overheads when one continuation can include all ready results.

These are hypotheses, not performance claims. Measure each cost separately. Tool I/O may be parallel, but the model remains serial.
