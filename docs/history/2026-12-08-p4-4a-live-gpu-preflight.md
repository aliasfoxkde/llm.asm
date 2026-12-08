# P4.4a — Live GPU preflight during calibration

## Result

Factored the read-only live CPU/GPU checks into `scripts/runtime_config_live.py` and reused them from calibration and runtime profile application. GPU calibration now checks the selected device under the exclusive lock before it creates output or starts CPU probes, then repeats the check before every GPU probe. Checks cover exact UUID, model, compute capability, VRAM, validated driver, configured power limit, utilization, allocated memory, and compute-process presence. Successful snapshots are attached to `gpu_live_preflights` in calibration JSON; the schema addition is optional so existing version 1 evidence remains valid.

The integration test makes the live check reject a busy GPU and verifies calibration exits with code 2 before the output directory is created. Unit tests validate successful state, idle rejection before the process query, power-limit drift, and missing configured limit. The live GPU command itself is mocked; **this change did not run another T5500 calibration or clear P0.7**.

## Validation

- `python3 -m py_compile` for the changed runtime/check/test modules — passed.
- `make test-runtime-config` — all component suites passed, including 5 live-check tests.
- `make test-first-run-calibration` — 6 calibration tests and 5 live-check tests passed.
- `make docs-check` — passed.
- `git diff --check` — passed.

## Scope limits

The idleness check is a point-in-time preflight before each probe, not continuous telemetry or a guarantee against another process starting immediately afterward. GPU load remains bounded by the explicit UUID, exclusive lock, and applicable physical gate. Full P5.3 live Automatic orchestration, Qwen4/Inkling runtime support, and the P0.7 physical power-path qualification remain open.
