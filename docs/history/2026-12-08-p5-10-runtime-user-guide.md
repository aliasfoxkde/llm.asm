# P5.10 — Runtime configuration user guide

Published a user-facing guide for the current runtime configuration controls and their boundaries. It explains Automatic recommendation, constrained Optimal selection, Custom measured-dimension preferences, allowlisted Expert edits and resets, profile bundle portability, runner plan-only versus explicit execution, and the per-device/model support matrix. The guide records that Qwen4/Inkling are not complete `llm.asm` runtime targets and does not promote upstream `llama.cpp` results into support claims.

The repository documentation map, root navigation, feature matrix, task index and Phase 5 checklist now link to the guide. P5.10 is complete. P5.7b parent measurements, P5.9 and live Automatic/service scheduling work remain open.

## Validation

- Verified the documented Expert paths `runtime.threads` and `runtime.context_tokens` against the CLI allowlist and the runtime config schema.
- `make docs-check` and `git diff --check` pass.
- Documentation-only change; no inference benchmark was run.

## Files

- [User guide](../user-guides/runtime-configuration.md)
- [User guide index](../user-guides/README.md)
- [Feature matrix](../FEATURES.md)
- [Phase 5 checklist](../tasks/phase-5-configuration-ux.md)
