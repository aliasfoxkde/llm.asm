# Single-agent session optimization roadmap

**Status:** proposed independent workstream  
**Branch base:** planning/inkling-cpu-quant-hybrid-autotune at d18f9a2847fc3d92e2858ea35ba22a94509490cf  
**Purpose:** move from opportunistic KV-prefix reuse to a tested, explicitly owned, efficient single-agent session.

## Objective

Deliver the smallest reliable session layer that makes one local model behave like a persistent, fast agent endpoint for Platform-Architecture. The model stays loaded, the conversation and cache have one owner, tool results can be grouped safely, repeated prompt overhead is reduced, and session state can be recovered after restart.

Do not attempt a universal inference scheduler. A single agent has a sequential reasoning loop; its independent tool calls can execute in parallel outside the model while the model session remains serialized.

## Delivery strategy

### Lane A — session correctness and coordinator

Build a standalone session core with deterministic state transitions, event log, revision control, idempotency, queueing, operation status and a narrow EngineAdapter protocol. Use fake engines and CPU fixtures first. This is independent of the model runtime and can proceed while P7 continues.

### Lane B — prompt/cache efficiency

Build an exact token ledger and incremental prompt builder. Treat existing full render/tokenize as the oracle. Quantify what is saved by avoiding repeated rendering/tokenization and request serialization. Only propose an append-suffix engine protocol if profiling shows line-protocol transfer/parse cost is material.

### Lane C — tool-call grouping and state recovery

Build an atomic tool-result batch transaction, then a session checkpoint manifest that pairs transcript state with existing ASKV cache snapshots. A restore mismatch must fall back safely.

### Lane D — agent-speed profile and performance evidence

Separate engine capacity from session working context. Benchmark small context budgets, thinking on/off, sampling profiles, output caps, streaming and logging. Measure task completion and tool correctness as well as tokens/sec.

## Phases

| Phase | Goal | Deliverable | Can proceed before P7? |
|---|---|---|---|
| SA0 | Freeze semantics and baseline | Contract, invariants and workload traces | Yes |
| SA1 | Core session state machine | Pure coordinator and fake-engine tests | Yes |
| SA2 | Queue, idempotency and cancellation | Deterministic serialized generation actor | Yes |
| SA3 | Append-only transcript and token ledger | Exact incremental prompt equivalence | Yes |
| SA4 | Tool-result batch transaction | One continuation for complete tool-call set | Yes |
| SA5 | Checkpoint and restore | Atomic session manifest + existing KV snapshot contract | Partly; manifest logic first, engine integration gated |
| SA6 | Context and low-overhead profiles | Explicit budget policy and benchmark matrix | Yes for planning/pure logic; engine profiles need baseline |
| SA7 | Adapter integration and performance gate | Narrow App/Engine adapter and single-agent benchmark | Requires current owner/P7/P8 conflict review |
| SA8 | Platform-Architecture integration | Supported client/session contract and operational runbook | Requires Platform-Architecture API integration |

## Architecture

### One process, one session, one writer

For the initial target:
- Start one inference process with --engines 1.
- One SessionCoordinator owns a SessionState.
- A FIFO queue serializes mutations and model generation.
- The engine is not accessed directly by HTTP handler threads.
- Read-only status and metrics are independent of the engine lease.
- Tool execution remains outside llm.asm. Parallel tool results return as a single validated append transaction.

Do not add a multi-session pool or continuous batching in this phase. If a second user/model session is later required, add it as a distinct product feature with an explicit memory budget.

### Event-sourced transcript, not full-history copies

Keep immutable turn/event segments and a current head. Store response IDs as references to revision/event heads. The linear fast path appends the new turn without copying the whole transcript for every response. Historical branching is a slower explicit path that restores/replays from a compatible checkpoint.

### Prompt token ledger

Cache token IDs for the stable prefix and completed committed segments. Record fingerprints so a tokenizer/template/tool schema change invalidates the correct region. Initially compare incremental assembly against a full prompt encode for every fixture. Remove the expensive oracle comparison from production only after tests and the canonical contract are established.

### KV boundary and checkpoint pairing

The engine's own cache is authoritative. Session metadata records the exact engine revision and token boundary acknowledged after a completed generation. A complete checkpoint combines the existing KV snapshot with transcript and session identity. Save to temporary paths, checksum, fsync and atomically publish a commit marker; partial checkpoints are ignored.

### Context budgeting

Set two values:
- engine hard capacity (process startup; chosen for memory constraints);
- session working budget (per conversation; chosen for agent-quality/latency trade-off).

The session layer reserves headroom for the next tool/assistant turn and never silently truncates. Long-term project knowledge, app inventory and infrastructure facts should live in Platform-Architecture files/knowledge systems; the active model context should carry only the relevant compact slice.

### Speed profile

Start with:
- one engine;
- no draft/speculation path;
- logprobs off;
- Qwen3 thinking disabled by default, with explicit escalation;
- bounded completion-token limits;
- a benchmark-selected context budget;
- stable system instructions and tool schema;
- streaming enabled only where user-visible latency matters.

Greedy sampling may be a useful fast tool profile, but use it only after measuring tool-call validity and task success. Keep a quality mode for work requiring more reasoning.

## Validation tiers

1. **Pure logic:** state-machine, revision, idempotency, event ordering and queue invariants.
2. **Prompt equivalence:** exact token-ID equality versus existing full rendering/tokenization.
3. **Engine protocol:** exact KV boundary, prefix hits and SAVE/LOAD pairing using existing CPU model fixtures.
4. **API integration:** multi-turn Responses API, tool-call output batch, retries, branches and concurrent clients.
5. **Agent workload:** realistic project/app/infrastructure tasks via Platform-Architecture; measure success and tool accuracy.
6. **Performance:** interleaved baseline/variant, repeated trials, median and tail latency, token counts and memory.

No speedup is claimed from fewer source lines or fewer requests alone. The model must do the same useful work with correct tool calls and output quality.

## Benchmark protocol

Capture a baseline using the existing server with --engines 1 and the same model/tokenizer/context for every variant.

Workloads:
- 30–50 turn sequential session with stable instructions and stable tool schemas;
- repeated tool cycles with 1, 3 and 8 independent calls, returning all results together;
- tool schemas changed mid-session;
- repeated idempotent request and stale revision;
- two concurrent request producers targeting one session;
- one client disconnect during streaming and explicit cancellation;
- long session crossing working-context thresholds;
- save/restore after several turns, then exact greedy continuation.

Record:
- prompt token count and engine-reported cached token count;
- render time and tokenization time;
- prompt IDs sent over the pipe (bytes and count);
- queue wait and generation ownership duration;
- TTFT, prefill time, decode time, inter-token latency and total turn latency;
- total process/model RSS, KV allocation and response-history memory;
- cache-prefix ratio, restarts, retries and checkpoint sizes;
- tool batch size, tool wait time and failed/duplicate results;
- task completion, tool selection/argument validity, repairs and user-visible quality.

Report medians, p95/p99 where sample count supports them, raw runs, model/tokenizer hashes, context, CPU/GPU target, compiler/build, request trace and sampling settings.

## Integration strategy

Avoid changing the current model runtime or P7/P8-owned files while the session core is developed. After SA1–SA6 are stable:
1. review whether P7/P8 have changed App, Engine, server or serve protocol ownership;
2. add a thin adapter that translates the existing App/Engine interface into SessionEngineAdapter;
3. wire behind an explicit single-session mode without changing legacy endpoints;
4. keep the existing /v1/chat/completions and /v1/responses paths as regression controls;
5. merge the session adapter separately from the model runtime changes.

If a server-file conflict is unavoidable, stop and prepare a narrow integration proposal rather than rebasing or modifying another agent's branch.

## Exit criteria

- A session is a real identified object with a single owner and monotonic revision.
- At most one generation mutates it; ordering/retry/cancel behavior is tested.
- Tool-result batches are atomic and deterministic.
- The transcript store avoids per-response full-history duplication.
- Incremental prompt/token assembly matches the canonical path exactly.
- Session checkpoints restore the exact transcript/KV boundary or fail closed.
- Context and speed profiles are measurable and reversible.
- A realistic single-agent workload demonstrates quality-preserving benefit before defaults change.
