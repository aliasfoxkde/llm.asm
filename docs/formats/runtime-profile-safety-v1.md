# Runtime profile safety v1

`llm.asm.runtime-profile-safety-state-v1` is persistent state for a profile-switch policy. `scripts/runtime_profile_safety.py` exposes deterministic transition, session and failure operations; state writes use a same-directory temporary file, `fsync` and atomic replacement. Concurrent writers must be serialized by the integrating service.

The score is a higher-is-better objective selected by the caller. A proposed profile must exceed the active score by the configured hysteresis fraction, and the cooldown deadline must have passed. Active sessions defer switching. An accepted switch records the previous active profile and score as last-known-good. A failure rolls back immediately while idle or sets `rollback_pending`; the final session close performs that deferred rollback. Missing last-known-good state returns `unavailable` without inventing a profile.

Tests cover near-threshold oscillation, cooldown, active-session protection, immediate/deferred rollback, missing fallback, session token misuse and state roundtrip. `runtime_config_runner.py --execute --safety-state PATH` uses these controls for its Qwen3 CLI invocation and serializes state updates with a lock. Rollback does not automatically retry the failed prompt or launch a replacement process. The controls remain opt-in, and no always-on serving process or automatic background tuning is wired. Callers must supply meaningful comparable scores and lifecycle events for every inference session they want protected.

State schema: [runtime-profile-safety-v1.schema.json](runtime-profile-safety-v1.schema.json). Implementation and tests: `scripts/runtime_profile_safety.py`, `scripts/test_runtime_profile_safety.py`, `make test-runtime-profile-safety`.
