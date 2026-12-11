# P5.1 Qwen3 runtime configuration contract

## Result

Defined runtime configuration v1 for controls already exposed by the Qwen3 `.asmbin` executable: global manual policy, model path/hash, backend and UUID, threads, context, output token cap, and sampling. Fields specify defaults, ranges, scope, ownership, and cross-field constraints. CPU and historically validated T5500 Volta examples use the pinned Qwen3-0.6B Q8_0 model identity.

Added a strict migration helper for documented legacy CLI options. It requires a verified model hash, preserves CLI defaults, validates v1 ranges, and rejects unsupported options rather than discarding them. This is not the P5.2 config-loading CLI. Automatic/Optimal/Custom/Expert modes and Qwen4/Inkling runtime controls remain unavailable.

## Validation

- `make test-runtime-config` — 8 tests passed, including schema checks, examples, migration defaults, legacy flag conversion, unknown-flag rejection, UUID constraints, and range failures.
- `make docs-check` — passed.
- `python3 -m compileall -q scripts/migrate_runtime_config.py scripts/test_runtime_config.py` — passed.
- `git diff --check` — passed.

## Evidence

- [Schema](../formats/runtime-config-v1.schema.json)
- [Contract and support boundaries](../formats/runtime-config-v1.md)
- [CPU example](evidence/2026-12-08-p5-1-runtime-config-cpu.json)
- [Volta example](evidence/2026-12-08-p5-1-runtime-config-volta.json)
- [Migration helper](../../scripts/migrate_runtime_config.py)
- [Tests](../../scripts/test_runtime_config.py)
