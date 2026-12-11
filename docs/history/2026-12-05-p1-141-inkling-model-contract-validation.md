# P1.141 Inkling model-contract validation

- **Date:** 2026-12-05
- **Result:** the pinned base-model metadata, 704-record role map/source-inventory identity, P1.132/133 sidecar validation, tokenizer/input contract, P1.131 template/stop preflight, adapter metadata and P1.138 192-pair export parity join consistently.
- **Validator:** [metadata-only contract validator](../../scripts/validate_inkling_model_contract.py); it checks the serialized 704-record sidecar against its independent validation digest and never reads tensor payloads, converts, loads, applies the adapter, or runs inference.
- **Validation:** six deterministic tests pass, including wrong model revision, inventory hash mismatch, runtime-enabled sidecar, changed model input pin, incorrect adapter pair count and false adapter execution claim. CLI validation of committed evidence passes. See [test log](evidence/2026-12-05-p1-141-contract-tests.txt).
- **Result contract:** [machine-readable validation](evidence/2026-12-05-p1-141-model-contract-validation.json) reports 704 source records and 192 matching adapter tensor payload pairs, while explicitly keeping conversion, execution and inference false. It records that the adapter's exact training-time base revision remains unknown.
- **Next:** P1.143 — deterministic top-logit comparison utility, kept disconnected from unsupported model execution.
