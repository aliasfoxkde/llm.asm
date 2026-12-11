# SA0 Baseline and Interface Map

**Date:** 2026-12-08  
**Branch:** planning/single-agent-session-optimization-2026-12  
**Base commit:** 6e665951409ce1282bd79a3ce1a6ed29fb635d46

## Source verification

Verified against current checkout:

| Source | Blob SHA | Status |
|--------|----------|--------|
| scripts/server.py | 7d77b343405cf3dbeb7197bf3dd1baec70f326cd | Matches source-lock.json |
| 01-qwen3-inference/serve.asm | 172810e16438af602ea12e1d66f3cf79fc4a0f52 | Matches source-lock.json |

## Existing architecture (verified)

### Engine layer (scripts/server.py:202-285)
- `Engine` class: one `asm-llm --serve` subprocess per engine
- `Engine.generate()`: sends `G` command with full prompt token IDs, receives `P`/`T`/`E`/`X` events
- KV cache: engine retains token IDs whose KV it holds (`self.cached`)
- On `E` (end): updates cached to `ids + out[:max(n_gen-1, 0)]`
- On failure/disconnect: restarts subprocess

### Pool layer (scripts/server.py:287-319)
- `Pool.acquire(ids)`: waits for free engine, selects by longest common prefix
- `Pool.release(e)`: returns engine to free list
- No FIFO ordering; no per-session lock

### App layer (scripts/server.py:538-820)
- `App.prepare_chat(p)`: renders full message history + tools + template → prompt IDs
- `App.run(ids, p, stream_cb)`: acquires engine, generates, releases
- Full render/tokenize on every request

### Responses API (scripts/server.py:987-1148)
- `previous_response_id`: loads prior conversation from `app.responses` OrderedDict
- Conversation stored as full cumulative list per response ID
- `responses_to_chat()`: merges instructions + history + new input

## Interface map for session layer

### What the session layer needs from the engine

| Interface | Current location | Session layer usage |
|-----------|------------------|---------------------|
| Generate tokens | `Engine.generate()` | Wrap in `SessionEngineAdapter.generate()` |
| KV boundary | `Engine.cached` length | Expose via `SessionEngineAdapter.kv_boundary()` |
| Lease acquisition | `Pool.acquire()` | Replace with explicit `SessionEngineAdapter.acquire_lease()` |
| Reset/restart | `Engine.restart()` | Expose via `SessionEngineAdapter.reset()` |
| Save/load KV | Assembly `SAVE`/`LOAD` | Expose via `SessionEngineAdapter.save_kv()`/`load_kv()` |
| Identity | Model/tokenizer files | Expose via `SessionEngineAdapter.identity()` |

### What the session layer provides

| Interface | Purpose |
|-----------|---------|
| `SessionCoordinator` | Single owner of session state, queue, generation |
| `SessionState_` | State machine with legal transitions |
| `EventLedger` | Append-only transcript |
| `TransactionManager` | Idempotency and retry handling |
| `SessionEngineAdapter` | Protocol for engine integration |

## Measurements available now

| Metric | Availability | Notes |
|--------|--------------|-------|
| State machine transitions | Test-verified | `test_session_core.py` |
| Queue ordering | Test-verified | `test_session_queue.py` |
| Idempotency | Test-verified | `test_session_core.py` |
| Revision monotonicity | Test-verified | `test_session_core.py` |
| Render time | Pending | Requires engine integration |
| Tokenization time | Pending | Requires engine integration |
| KV prefix reuse | Pending | Requires engine integration |
| TTFT/prefill/decode | Pending | Requires engine integration |

## No-touch list (confirmed)

- scripts/server.py
- 01-qwen3-inference/serve.asm, main.asm, gpu.asm
- shared/**, Makefile
- .github/workflows/**
- docs/README.md, docs/TASKS.md, docs/ROADMAP.md, docs/FEATURES.md, docs/PRACTICES.md
- P3/P7/P8 task files and implementations