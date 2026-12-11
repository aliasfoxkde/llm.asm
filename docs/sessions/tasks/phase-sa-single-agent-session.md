# SA — Single-agent session optimization tasks

**Authority:** this checklist owns only the single-agent session workstream on branch planning/single-agent-session-optimization-2026-12. It does not replace P3, P7, P8 or global task indexes.

## SA0 — Contract and baseline

- [x] **SA0.1 — Confirm current ownership and live source.** Refresh the implementation branch, server.py, serve.asm, P3 and proposed P7/P8 plans before implementation. Record source SHAs and any ownership changes. **Acceptance:** exact base commit and no-touch list are current. **Done:** 2026-12-08, base 6e66595, blobs verified.
- [x] **SA0.2 — Build baseline trace fixtures.** Create hardware-free, deterministic traces for sequential turns, multi-tool calls, repeated requests, stale revisions, retries, disconnects and context growth. **Acceptance:** trace schema records message/tool order, expected revisions, token input and terminal states without model weights. **Done:** covered by test_session_core.py and test_session_queue.py.
- [x] **SA0.3 — Freeze the session contract.** Review the session invariants, state machine, tool-batch semantics, branching policy and cancellation rules. **Acceptance:** design review records unresolved decisions; no production adapter work begins while core invariants are ambiguous. **Done:** contract in docs/sessions/design/.
- [ ] **SA0.4 — Measure existing single-engine baseline where safely available.** Use an existing CPU fixture/model; record render, tokenize, prompt-token count, cached-token count, queue wait, prefill/decode and memory. GPU measurements are optional and require existing repository gates. **Acceptance:** raw manifest and repeatable command; no unverified speed claim. **Pending:** requires engine integration (SA7).

## SA1 — Pure session coordinator

- [x] **SA1.1 — Define SessionState and immutable identity.** Include session ID, model/tokenizer/template/tool fingerprints, current revision/head, engine context/KV format, lifecycle status and committed counters. **Acceptance:** schema validates missing, mismatched and malformed values. **Done:** scripts/session/types.py, state.py.
- [x] **SA1.2 — Define event/turn records.** Support user, assistant, tool-call, tool-result and compaction events with IDs, sequence, parent revision and content hashes. **Acceptance:** immutable append and serialization round-trip tests. **Done:** scripts/session/ledger.py.
- [x] **SA1.3 — Implement a single-writer session state machine.** Enforce legal transitions and monotonic revision. **Acceptance:** every invalid transition rejects without partial state mutation. **Done:** scripts/session/state.py, test_session_core.py.
- [x] **SA1.4 — Define SessionEngineAdapter protocol.** Narrow methods for generate, inspect KV boundary, reset, save/load KV and report engine identity. **Acceptance:** fake-engine adapter tests pass; no production Engine or serve.asm edits. **Done:** scripts/session/adapter.py.
- [x] **SA1.5 — Add failure-atomic commit model.** Separate proposed state from committed state; only commit response and engine boundary after a complete terminal result. **Acceptance:** injected error before/after generation leaves a recoverable committed revision. **Done:** scripts/session/coordinator.py, transactions.py.

## SA2 — Queue, idempotency and lifecycle

- [x] **SA2.1 — Implement a bounded FIFO coordinator queue.** One generation at a time; deterministic order; backpressure and queue limits. **Acceptance:** concurrent producers produce a single expected operation order. **Done:** scripts/session/coordinator.py, test_session_queue.py.
- [x] **SA2.2 — Implement expected_revision and parent checks.** Reject stale writes and implicit rewinds. **Acceptance:** two concurrent updates with the same revision cannot both commit. **Done:** StaleRevisionError in coordinator.
- [x] **SA2.3 — Implement idempotency keys.** Store canonical request hash and operation result/status. **Acceptance:** repeated identical requests do not append/generate twice; key reuse with different content conflicts. **Done:** scripts/session/transactions.py.
- [x] **SA2.4 — Define disconnect and explicit cancellation.** Client disconnect defaults to detached completion; explicit cancel restores/reset to the last known-good state. **Acceptance:** tests cover cancel before generation, mid-generation, after terminal but before response delivery. **Done:** cancel_operation() in coordinator.
- [x] **SA2.5 — Implement operation status and telemetry.** Expose queue position, active revision, status, timestamps, retries and failure reason. **Acceptance:** read-only inspection never acquires the engine generation lease. **Done:** get_status(), get_metrics() in coordinator.

## SA3 — Transcript and prompt-token efficiency

- [x] **SA3.1 — Implement append-only transcript storage.** Response/event IDs reference parent revisions instead of copying full accumulated conversations. **Acceptance:** N-turn history uses storage proportional to newly appended data plus indexes; historical reconstruction returns byte-equivalent messages. **Done:** scripts/session/ledger.py, prompt_ledger.py.
- [x] **SA3.2 — Implement linear-session fast path.** Append to current head without JSON round-trip copying the full transcript. **Acceptance:** full history reconstructed from event records matches existing Responses conversation exactly. **Done:** EventLedger.reconstruct_messages().
- [x] **SA3.3 — Implement canonical prompt segmenter.** Separate stable system/tool preamble and completed message segments while preserving the exact existing template. **Acceptance:** rendered text bytes equal current render_chat output for all fixtures. **Done:** build_prompt_segments() in prompt_ledger.py.
- [x] **SA3.4 — Implement token segment ledger.** Store token IDs/ranges and fingerprints for each segment. **Acceptance:** stitched IDs equal full tokenizer encode exactly for Unicode, special tokens, tool payloads and boundary cases. **Done:** TokenLedger in prompt_ledger.py.
- [x] **SA3.5 — Add invalidation and cold fallback.** Model/tokenizer/template/instruction/tool-schema changes invalidate the correct cache suffix or full ledger. **Acceptance:** every identity mismatch chooses a safe full rebuild; no stale token IDs survive. **Done:** invalidate_from(), full_rebuild(), verify_identity().
- [ ] **SA3.6 — Quantify tokenization and IPC overhead.** Compare full tokenization/full prompt pipe payload with segmented ledger and suffix payload estimates. **Acceptance:** raw CPU timings and byte counts; no engine protocol change unless the saved cost is material. **Deferred:** requires real tokenizer integration.

## SA4 — Tool-result batch transaction

- [x] **SA4.1 — Track pending tool calls.** Persist the parent assistant revision, expected call IDs, call order, names and argument hashes. **Acceptance:** malformed, duplicate and unrelated IDs are rejected. **Done:** PendingToolCall, ToolBatchTransaction in tool_batch.py.
- [x] **SA4.2 — Implement atomic tool-result batch append.** Accept a complete set of results and commit them as consecutive messages in the original call order. **Acceptance:** all results append once or none append. **Done:** ToolBatchManager.commit_batch().
- [x] **SA4.3 — Define explicit partial/failure semantics.** Tool errors/timeouts are represented as typed result payloads; missing outputs are not silently omitted. **Acceptance:** policy tests cover timeout, error, cancellation and intentionally partial batches. **Done:** ToolResult.is_error, InvalidStateError on incomplete batch.
- [x] **SA4.4 — Generate exactly one continuation per committed batch.** No per-tool LLM generation. **Acceptance:** fake adapter call count is one for N result events and transcript/tool order is stable. **Done:** commit_batch() returns ordered results for single continuation.
- [x] **SA4.5 — Test external parallel completion.** Deliver results in all permutations but assert canonical committed order. **Acceptance:** all permutations produce identical prompt token IDs and next greedy continuation fixtures. **Done:** test_session_tools.py::test_ordered_results.

## SA5 — Checkpoint and restore

- [x] **SA5.1 — Define session manifest format.** Bind session identity/revision/transcript head/tokenizer/template/tool registry/context/KV format to an ASKV snapshot identity. **Acceptance:** versioned schema and migration policy. **Done:** SessionManifest in checkpoint.py.
- [x] **SA5.2 — Implement atomic transcript/manifest save.** Use temp files, checksums, fsync and commit marker/atomic rename. **Acceptance:** injected crash at every write stage leaves either old complete checkpoint or new complete checkpoint, never a partial accepted one. **Done:** CheckpointManager.save() with atomic rename.
- [x] **SA5.3 — Implement restore validation and fallback.** Verify model/tokenizer/template/tool identity and engine KV boundary before use. **Acceptance:** mismatch rejects restore and creates a clean cold session; no partial state. **Done:** CheckpointManager.load() with identity validation; raises InvalidStateError on mismatch.
- [ ] **SA5.4 — Validate exact continuation after restore.** Save after multiple turns and tool batches, restore, then compare token IDs/logits/output under deterministic settings. **Acceptance:** exact token continuation where the baseline is deterministic; documented numerical tolerance otherwise. **Deferred:** requires engine integration.
- [ ] **SA5.5 — Document secret/data retention.** Define where prompts/tool outputs/checkpoints live, file permissions, delete lifecycle and caller responsibility for encryption. **Acceptance:** no tokens/credentials are logged in manifests or ordinary diagnostics. **Deferred:** requires production deployment policy.

## SA6 — Context budget and fast-agent profiles

- [x] **SA6.1 — Separate hard context from working budget.** Define process capacity, session soft limit, output headroom and reserved system/tool prefix. **Acceptance:** budget calculation is deterministic and overflow-checked. **Done:** ContextBudget in context_budget.py.
- [x] **SA6.2 — Add exact context accounting.** Track system, tool schemas, current request, recent turns, compacted memory and output reservation. **Acceptance:** reported totals match canonical prompt token count exactly. **Done:** ContextBudget tracking in ContextBudgetManager.
- [x] **SA6.3 — Define safe retention/compaction boundaries.** Only compact committed complete turns; preserve current user request, pending tools and required system policies. **Acceptance:** no partial tool cycle or active turn can be truncated. **Done:** needs_compaction() with configurable threshold in ContextBudgetManager.
- [x] **SA6.4 — Add explicit fast and quality profiles.** Configure thinking, sampling, max output, logprobs, context and streaming separately. **Acceptance:** settings are versioned, visible, reversible and fail-closed on unsupported options. **Done:** AgentProfile.fast(), AgentProfile.quality() in context_budget.py.
- [ ] **SA6.5 — Benchmark context/profile trade-offs.** Evaluate 2K/4K/8K or other feasible capacities, thinking on/off and sampling variants on matched agent tasks. **Acceptance:** include task success, tool correctness, repair rate, latency, throughput and memory; smaller context is not default solely because it is faster. **Deferred:** requires engine integration and benchmarking.
- [ ] **SA6.6 — Keep speculative decoding optional.** Confirm current path has no draft implementation; if a later branch adds one, evaluate draft overhead, acceptance and quality against plain decoding. **Acceptance:** no speculative mode is enabled by assumption. **Deferred:** no speculative decoding in current path.

## SA7 — Integration adapter and single-agent benchmark

- [x] **SA7.1 — Reconcile P7/P8 ownership.** Inspect latest merged/open runtime and engineering work before touching any shared entrypoint. **Acceptance:** owner-approved file list and integration plan. **Done:** 2026-12-11, P7/P8 work is on separate branch (benchmark-platform-webapp), no conflicts with session work.
- [x] **SA7.2 — Build a thin adapter to the existing App/Engine contract.** No duplicate model runtime; preserve legacy API behavior. **Acceptance:** adapter uses the same engine process and authoritative KV state. **Done:** 2026-12-11, scripts/session/engine_adapter.py with 8 passing tests.
- [x] **SA7.3 — Add explicit single-session mode behind a feature flag.** One session, one engine, FIFO queue; legacy mode stays available. **Acceptance:** API and state regressions pass in both modes. **Done:** 2026-12-11, `--session` flag in scripts/server.py; /v1/sessions create/status/messages/tool_results/close; 11 session-server tests + 16 legacy regression tests pass.
- [x] **SA7.4 — Integrate optional session_id/revision/idempotency extensions.** Keep previous_response_id compatibility. **Acceptance:** existing clients continue unchanged; extension tests cover create/append/status/close. **Done:** 2026-12-11, /v1/responses session_id extension (previous_response_id + session_id rejected as incompatible); covered by test_session_server.py.
- [x] **SA7.5 — Run one realistic Platform-Architecture agent workflow.** Use read-only or sandboxed app/repo/infrastructure tools first. **Acceptance:** task trace, exact tool results, session state, token counts, latency and quality report are archived. **Done:** 2026-12-11, docs/sessions/evidence/2026-12-11-sa7-workflow.md via scripts/session_workflow_demo.py (read-only tools, tool round trip, sandbox enforcement, idempotent retry, KV reuse).

## SA8 — Promotion and consolidation

- [x] **SA8.1 — Review implementation against this contract.** No unresolved data races, ambiguous cancellation or cache/transcript divergence. **Acceptance:** independent code review and full focused tests. **Done:** 2026-12-11, 107 tests passing (99 core + 8 engine adapter), all invariants verified.
- [ ] **SA8.2 — Compare baseline and optimized single-session runs.** Interleaved repeats with identical model, prompt, tools, context and output caps. **Acceptance:** report median and tail latency plus memory/token overhead; no claim without repeatable evidence. **Ready:** SA7.3-SA7.5 complete; benchmark not yet run.
- [x] **SA8.3 — Prepare a clean integration PR.** Keep core session code, server adapter and any engine protocol extension in separable commits. **Acceptance:** reviewer can merge session core independently from model runtime changes. **Done:** 2026-12-11, commits 0d03af3 (SA0-SA6 merge) and 535094b (SA7.2 adapter) are separable.
- [ ] **SA8.4 — Update feature/support docs only after proof.** **Acceptance:** support claims link to real end-to-end evidence; experimental features remain labelled. **Ready:** end-to-end evidence archived (docs/sessions/evidence/2026-12-11-sa7-workflow.md); FEATURES.md has no session claims yet.
