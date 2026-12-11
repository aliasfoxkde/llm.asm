# P5.6 — allowlisted Expert config editor

**Status:** complete for reversible editing of the existing runtime-config v1 controls. Unsupported hardware-specific tuning families are intentionally rejected until the runtime exposes and validates them.

## Behavior

`runtime_config_cli.py expert` takes a current config, a same-model defaults config, hardware/model fingerprints, optional physical-gate declarations and GPU-visibility claims. Repeated `--override PATH=JSON` edits are limited to backend/device UUID, threads, context, output-token cap and existing sampling fields. Repeated `--reset PATH` restores those values from the defaults config. Duplicate edits, set/reset conflicts, wrong model identity, malformed JSON, invalid config values and unknown paths fail before producing an eligible config. The final config passes capability validation and is printed with active overrides and reset paths; it is never applied to inference or persisted automatically.

CPU ISA/build selection, CPU affinity, per-GPU batch, quantization selection, KV settings, DFlash2, table cache and expert placement have no validated config/runtime controls and are listed as unsupported. A user's attempt to set one through the editor returns a structured error.

## T5500 validation

The command ran offline against the live T5500 hardware fingerprint, Qwen3 fingerprint and matching model artifact. Starting from a one-thread/512-token-context config, it set threads to five and reset context to the base value 256. The result was `eligible`; `active_overrides` lists the thread override and reset metadata lists the context reset. A second invocation attempted `runtime.cpu_isa` and exited 2 with `unsupported_expert_option:runtime.cpu_isa`. No model inference or GPU workload ran.

Raw outputs: [validated reset/override](evidence/2026-12-08-p5-6-expert-mode/expert-valid.json), [unsupported option rejection](evidence/2026-12-08-p5-6-expert-mode/expert-unsupported-option.json).

## Validation

- `scripts/test_runtime_config_expert.py`: 6 tests pass for valid overrides, reset behavior, unsupported control families, malformed values, conflicts, model identity, CLI validation and schema.
- `make test-runtime-config`, `ruff check`, `mypy --follow-imports=silent scripts/runtime_config_cli.py`, Python compilation, result-schema validation, `make docs-check` and `git diff --check` pass.

## Remaining boundary

This is an offline edit-and-validate command. Users still decide whether to save the returned config or apply it using the separate provenance-checked runner. Unsupported tuning controls remain unavailable, and Expert mode adds no Qwen4/Inkling runtime support.
