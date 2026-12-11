# P5.2 offline runtime configuration CLI

## Result

Added `scripts/runtime_config_cli.py` with `dump` and `validate` subcommands. `dump` emits normalized stable JSON and names unsupported fields. `validate` checks the v1 configuration shape, fingerprint digests, the local model-file SHA-256, architecture/quantization support, backend evidence, supplied device capabilities, CUDA visibility, and explicitly supplied physical safety gates. It reports detected capabilities, selection, unsupported options, and rejection reasons.

This is an offline evidence validator. It does not probe live hardware, establish snapshot freshness, load a model, or apply the settings to an inference runtime. A missing model artifact or missing physical gate fails eligibility. No profile selection is implemented (`selected_profile` is null). The checked-in Qwen3 fingerprint preserves unknown metadata as unknown and is not evidence that the model artifact is present in this worktree.

## Validation

- `make test-runtime-config` — 8 migration/schema tests and 11 CLI tests passed.
- Tests cover supported CPU eligibility, Volta physical-gate rejection/acceptance, CUDA visibility, Qwen4 rejection, backend/hash mismatch, tampered fingerprints, unsupported fields, dump output, missing local model artifact, and a deterministic local-file hash fixture.
- `python3 -m compileall -q scripts/migrate_runtime_config.py scripts/runtime_config_cli.py scripts/test_runtime_config_cli.py` — passed.
- `git diff --check` — passed.

## Evidence

- [Qwen3 model/runtime fingerprint](evidence/2026-12-08-p5-2-model-fingerprint-qwen3.json)
- [CLI implementation](../../scripts/runtime_config_cli.py)
- [CLI tests](../../scripts/test_runtime_config_cli.py)
- [Runtime configuration contract](../formats/runtime-config-v1.md)

The CPU example's model path does not resolve to an artifact in the current checkout. Running `validate` on it correctly returns ineligible with `model_file_not_found_or_unreadable`; the positive validation test uses an ephemeral deterministic fixture whose computed hash is checked by the CLI.
