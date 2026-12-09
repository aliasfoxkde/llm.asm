# SA3-SA6 Completion Report

**Date:** 2026-12-08  
**Branch:** planning/single-agent-session-optimization-2026-12  
**Starting commit:** 0007fc3 (SA0-SA2 completion)

## Summary

Implemented SA3 (prompt/token ledger), SA4 (tool-batch transactions), SA5 (checkpoint/restore), and SA6 (context budget/profiles) for the single-agent session optimization workstream. All implementation is isolated under `scripts/session/` with deterministic tests. No production files were modified.

## Files added

### Implementation (scripts/session/)
| File | Purpose |
|------|---------|
| `prompt_ledger.py` | Token segment ledger, prompt segmenter, identity fingerprints |
| `tool_batch.py` | Pending tool-call tracking, atomic batch transactions |
| `checkpoint.py` | Session manifest, atomic save/restore, validation |
| `context_budget.py` | Context budget, usage tracking, fast/quality profiles |

### Tests
| File | Tests | Coverage |
|------|-------|----------|
| `scripts/test_session_ledger.py` | 14 | Segment identity, token ledger, invalidation, rebuild |
| `scripts/test_session_tools.py` | 15 | Pending calls, batch transactions, ordering, errors |
| `scripts/test_session_checkpoint.py` | 9 | Manifest, atomic save, restore validation, corruption |
| `scripts/test_session_budget.py` | 16 | Budget limits, usage tracking, profiles, compaction |

## Task status

### SA3 — Transcript and prompt-token efficiency
- [x] SA3.1 — Append-only transcript storage (ledger.py, prompt_ledger.py)
- [x] SA3.2 — Linear-session fast path (EventLedger.reconstruct_messages)
- [x] SA3.3 — Canonical prompt segmenter (build_prompt_segments)
- [x] SA3.4 — Token segment ledger (TokenLedger)
- [x] SA3.5 — Invalidation and cold fallback (invalidate_from, full_rebuild)
- [ ] SA3.6 — Quantify tokenization overhead (deferred: requires real tokenizer)

### SA4 — Tool-result batch transaction
- [x] SA4.1 — Track pending tool calls (PendingToolCall, ToolBatchTransaction)
- [x] SA4.2 — Atomic tool-result batch append (ToolBatchManager.commit_batch)
- [x] SA4.3 — Partial/failure semantics (ToolResult.is_error, InvalidStateError)
- [x] SA4.4 — One continuation per batch (ordered results)
- [x] SA4.5 — Parallel completion test (test_ordered_results)

### SA5 — Checkpoint and restore
- [x] SA5.1 — Session manifest format (SessionManifest)
- [x] SA5.2 — Atomic transcript/manifest save (atomic rename)
- [x] SA5.3 — Restore validation and fallback (identity check, cold_start)
- [ ] SA5.4 — Validate exact continuation (deferred: requires engine)
- [ ] SA5.5 — Document secret/data retention (deferred: deployment policy)

### SA6 — Context budget and fast-agent profiles
- [x] SA6.1 — Separate hard context from working budget (ContextBudget)
- [x] SA6.2 — Exact context accounting (ContextUsage)
- [x] SA6.3 — Safe retention/compaction boundaries (should_compact)
- [x] SA6.4 — Fast and quality profiles (FAST_PROFILE, QUALITY_PROFILE)
- [ ] SA6.5 — Benchmark trade-offs (deferred: requires engine)
- [ ] SA6.6 — Speculative decoding (deferred: not in current path)

## Test results

```
$ python3 -m pytest scripts/test_session_*.py -v
============================== 80 passed in 0.55s ==============================
```
## Guarantees demonstrated

### SA3 (Prompt/Token Ledger)
1. **Segment identity:** Fingerprint changes when tokenizer/template/instruction/tool changes.
2. **Incremental append:** Tokens appended without full re-tokenization.
3. **Invalidation:** `invalidate_from()` removes segments and adjusts totals.
4. **Full rebuild:** Oracle path re-tokenizes everything from scratch.
5. **KV boundary:** Cannot decrease; tracks engine-acknowledged prefix.

### SA4 (Tool Batch)
1. **Pending tracking:** Only valid outstanding calls can receive results.
2. **Atomic commit:** Batch commits only when all results are in.
3. **Ordered results:** Results serialized in declared call order.
4. **Error handling:** Duplicate/unknown call_id raises InvalidStateError.
5. **Single continuation:** commit_batch() returns ordered results for one generation.

### SA5 (Checkpoint)
1. **Atomic save:** Temp file + rename prevents partial writes.
2. **Checksum validation:** Corrupted checkpoints rejected.
3. **Identity validation:** Mismatched identity triggers cold start.
4. **Cold fallback:** Failed restore returns cold_start=True.

### SA6 (Context Budget)
1. **Budget limits:** working_budget derived from engine_capacity minus reserved_output.
2. **Usage tracking:** system_prefix, conversation, compacted tokens tracked separately.
3. **Compaction:** needs_compaction() with configurable threshold.
4. **Profiles:** AgentProfile.fast() (512 output, no thinking), AgentProfile.quality() (2048 output, thinking enabled).

## Public internal interfaces

```python
# Prompt ledger
from session.prompt_ledger import TokenLedger, SegmentIdentity, build_prompt_segments

identity = SegmentIdentity(
    tokenizer_hash="tok1",
    template_id="qwen3",
    system_instruction_hash="sys1",
    tool_registry_hash="tool1",
)
ledger = TokenLedger(identity, tokenize_fn)
ledger.append_segment("user", "Hello")
ledger.invalidate_from(1)  # Remove from index 1 onward
ledger.full_rebuild([("system", "Sys"), ("user", "Usr")])

# Tool batch
from session.tool_batch import ToolBatchManager, ToolBatchTransaction

mgr = ToolBatchManager()
batch = mgr.begin_batch("msg_1", tool_calls)
mgr.add_result(ToolResult(call_id="c1", output="done"))
results = mgr.commit_batch()  # Raises if incomplete

# Coordinator integration
from session.coordinator import SessionCoordinator

coord = SessionCoordinator(identity, adapter)
coord.add_tool_result(ToolResult(call_id="c1", output="done"))
coord.commit_tool_batch(expected_revision, idempotency_key)

# Checkpoint
from session.checkpoint import CheckpointManager, SessionManifest

ckpt = CheckpointManager(checkpoint_dir=".checkpoints")
manifest = SessionManifest.from_session(identity, state, revision, events, kv_boundary)
path = ckpt.save(session_id, manifest, events)
loaded_manifest, loaded_events = ckpt.load(session_id, expected_identity)

# Context budget
from session.context_budget import ContextBudgetManager, AgentProfile, ProfileName

profile = AgentProfile.fast(context_capacity=4096)
mgr = ContextBudgetManager(4096, profile)
mgr.set_system_prefix_tokens(500)
mgr.add_conversation_tokens(1000)
mgr.can_fit(500)
mgr.needs_compaction(threshold=0.9)
```

## Remaining blockers and dependencies

1. **SA3.6 (tokenization overhead):** Requires real tokenizer integration for accurate measurements.
2. **SA5.4 (exact continuation):** Requires engine integration to validate token/logit equivalence.
3. **SA5.5 (secret retention):** Requires production deployment policy decision.
4. **SA6.5 (benchmark):** Requires engine integration and matched agent tasks.
5. **SA6.6 (speculative decoding):** Not present in current codebase; future work.
6. **SA7 (integration):** Gated by P7/P8 ownership reconciliation.

## Recommended next atomic tasks

1. **SA7.1:** Reconcile P7/P8 ownership before touching server.py.
2. **SA7.2:** Build thin adapter to existing App/Engine contract.
3. **SA3.6:** Integrate real tokenizer for overhead measurement.
4. **SA5.4:** Add engine-level continuation validation.

## No-touch list respected

- scripts/server.py — not modified
- 01-qwen3-inference/*.asm — not modified
- shared/**, Makefile — not modified
- .github/workflows/** — not modified
- Global docs indexes — not modified
- P3/P7/P8 task files — not modified