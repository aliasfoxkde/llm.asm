# SA7.5 Realistic Agent Workflow Evidence

**Date:** 2026-12-11 06:11 CST
**Branch:** stable @ 5253ecc
**Model:** `models/qwen3-0.6b-q8_0.asmbin`
**Binary:** `build/asm-llm`
**Session:** `sess_9ce56c7588be44a888b65ab1` (closed after run)

## Workflow

Read-only Platform-Architecture agent workflow against the single-session API:
a session with `list_dir` / `read_file` tools (executed client-side, sandboxed
to the repository root), two repository questions, one idempotent retry.
Tool round trips are best-effort: the 0.6B model may not emit tool calls.

## Per-turn metrics

| Turn | HTTP | Latency (ms) | Prompt tok | Compl. tok | KV cached | Revision | State | Tool calls |
|------|------|--------------|------------|------------|-----------|----------|-------|------------|
| T1 list_dir | 200 | 5898.1 | 240 | 18 | 0 | 2 | awaiting_tools | list_dir |
| T2 read_file | 200 | 1643.0 | 322 | 22 | 270 | 6 | ready | - |
| T3 idempotent retry | 200 | 1.8 | - | - | - | 6 | - | - |

## Transcript

### T1 list_dir

Tool call: `list_dir` {"path": "/"}
Tool result `call_0aa8e570fe524e6aa03da9e5`: `{"error": "path escapes repository root: /"}`

Continuation (HTTP 200, 1434.2 ms, rev 4, ready): The files in the scripts directory are: scripts/main.asm, scripts/utils.asm, and scripts/variables.asm.

### T2 read_file

Assistant: The files in the scripts directory are: scripts/main.asm, scripts/utils.asm, and scripts/variables.asm.


### T3 idempotent retry

Returned operation `op_8ecdc853ee284be697eb48058c9135c7` (same as T2: True).


## Final session state

```json
{
  "session_id": "sess_9ce56c7588be44a888b65ab1",
  "state": "ready",
  "revision": 6,
  "event_count": 6,
  "kv_boundary": 343,
  "queue_length": 0,
  "active_operation": null,
  "pending_tool_calls": [],
  "created_at": 1796991078.1126826
}
```

## Quality notes

- Protocol, state machine, revision control and idempotency are verified by
  `scripts/test_session_server.py` (11 tests) and the session unit suite
  (107 tests); this run adds real-engine end-to-end evidence.
- Tool calling with a 0.6B model is best-effort; the run records whatever
  the model actually emitted. Absence of tool calls is a model capability
  finding, not a session-layer defect. The sandbox rejected out-of-root
  tool arguments as designed.
- KV cache reuse: 270 cached
  prompt tokens across turns; the incremental prompt path reuses the engine
  prefix instead of reprocessing the full conversation.
- Idempotent retry returned the original operation in
  1.8 ms
  (no generation), with the same operation_id as the original turn.

## Reproduce

```
python3 scripts/session_workflow_demo.py
```
