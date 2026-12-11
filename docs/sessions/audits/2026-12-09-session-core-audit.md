# Session-core correctness audit

**Date:** 2026-12-09  
**Branch:** `planning/single-agent-session-optimization-2026-12`  
**Base:** `e906eb9f2df57252884170e47fd396ea9524bae3`

## Scope

Read-only audit of the standalone SA1–SA6 implementation under `scripts/session/` and its focused tests. Production integration remains gated by SA7.1; `scripts/server.py`, `01-qwen3-inference/`, shared code, Makefile and CI were not changed.

## Findings

1. **Critical: queued operations can commit against a stale revision.** The worker pops an operation without revalidating `expected_revision` against the current head. A second queued operation submitted at revision 0 can append after the first operation advances the head to revision 2, violating the contract and producing an event whose parent is not the current head.

2. **Critical: generation is not atomic with transcript publication.** The worker appends the user event before generation. A generation failure leaves that event committed while the operation fails, and cancellation does not restore the prior revision. This violates the failure-atomic commit model and the known-good-boundary requirement.

3. **Critical: the state machine never enters `GENERATING`.** The worker changes only the operation status. Consequently the legal `QUEUED -> GENERATING -> READY/AWAITING_TOOLS` path is untested and the session can report `QUEUED` while generation is active.

4. **High: tool-batch commit is not atomic.** `ToolBatchManager.commit_batch()` clears the active batch before `_submit_mutation()` can fail on revision, state or queue capacity. A rejected commit therefore loses the collected results.

5. **High: tool results are not validated against the pending assistant turn.** `submit_tool_results()` accepts arbitrary call IDs and can enqueue a result without an active batch. The coordinator’s separate `add_tool_result()` path is not connected to the queued operation.

6. **High: operation lookup is incorrect.** `get_operation()` searches idempotency records by operation ID although records are keyed by idempotency key. Completed operations are also not retained outside the queue, so their reconstructed `Operation` loses kind, payload and expected revision.

7. **Medium: cancellation has a race and no rollback.** A queued operation can be cancelled after the worker has popped it but before `_cancel_events` is installed. The cancellation request is then lost. Active cancellation also does not restore the pre-operation transcript/KV boundary.

8. **Medium: checkpoint save is not crash-safe as documented.** It uses a fixed `.tmp` path, does not fsync the directory, and does not write the declared commit marker. Concurrent saves can overwrite one another’s temporary file.

9. **Medium: checkpoint integrity is weaker than claimed.** The manifest checksum covers serialized metadata but not event content directly; event checksums are validated separately. `SessionManifest.from_session()` serializes `ToolBatch` through `__dict__`, which is not a stable JSON contract.

10. **Medium: prompt/token equivalence is not demonstrated.** `build_prompt_segments()` is explicitly simplified and does not use the production chat template. `TokenLedger` concatenates independently tokenized segments, which is not generally equivalent to tokenizing the rendered prompt. The existing tests do not compare against `render_chat()`/the real tokenizer.

11. **Medium: tests do not establish the claimed invariants.** Queue/cancellation tests tolerate stale revisions and timing races; tool tests exercise the manager but not a complete coordinator tool cycle; checkpoint tests do not inject crashes or verify directory durability.

## Required remediation order

1. Make operation processing revalidate revision and state under the coordinator lock.
2. Stage user/tool events and assistant output in a proposed transaction; publish only after generation completes successfully.
3. Enforce the full session state transition and restore a known boundary on cancellation/failure.
4. Make tool-batch commit transactional and validate every result against the pending assistant turn.
5. Retain completed operation records and fix operation lookup.
6. Strengthen checkpoint atomicity and integrity tests.
7. Keep SA3.3/SA3.4 marked incomplete until exact production-template/tokenizer equivalence is measured.