# P4.12 — Runtime profile safety controls

**Captured:** 2026-12-09 UTC
**Repository:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
**Status:** implemented and validated in the Qwen3 CLI runner with opt-in persistent state.

## Change

Added `scripts/runtime_profile_safety.py` and a versioned state schema. The Qwen3 runtime runner accepts `--safety-state PATH` on `--execute`. It serializes state changes with a process lock and persists state through fsync plus atomic replacement. Higher-is-better recommendation scores must clear configured hysteresis; transitions also respect cooldown and active-session leases. Successful execution updates last-known-good. Failed execution restores the last-known-good profile identity immediately when idle, or defers that state rollback until active sessions drain. The runner does not automatically retry the failed prompt on the fallback profile. If a first profile fails before a known-good profile exists, the failed active selection is cleared.

Safety remains opt-in to preserve the existing runner workflow for callers that do not supply a state path. The default cooldown is 300 seconds and hysteresis is 5%; both are configurable. Plan-only mode does not mutate safety state.

## Validation

- Seven state-machine tests cover near-threshold oscillation, cooldown, active-session blocking, duplicate/missing session IDs, immediate and deferred rollback, missing fallback, and persistent state roundtrip.
- The runtime runner suite passed five tests. Its execution case verifies successful runs establish last-known-good, simulated nonzero exit is handled, and session leases are cleared.
- Ruff, formatting, focused mypy on the safety policy module, `make test-runtime-profile-safety`, `make docs-check` and `git diff --check` passed.
- No T5500 inference workload ran for this state-policy change. This validates the Qwen3 CLI runner path under mocked process execution, not long-lived server request lifecycle integration.

## Evidence

- [Safety-state contract/schema](../formats/runtime-profile-safety-v1.md)
- `scripts/runtime_profile_safety.py` and `scripts/test_runtime_profile_safety.py`
- `scripts/runtime_config_runner.py` and `scripts/test_runtime_config_runner.py`
