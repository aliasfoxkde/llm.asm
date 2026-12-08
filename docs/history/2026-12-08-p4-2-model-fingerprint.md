# P4.2 model and runtime-contract fingerprints

## Result

Added the v1 model fingerprint contract and deterministic golden manifests for the ISTA Qwen4 IQ3_XXS model with its BF16 n-gram artifact and Pi-Agent LoRA, and the pinned Inkling IQ3_S artifact with tokenizer/template hashes and a source-verified tensor histogram. The model digest and runtime-contract digest are separate, so changing KV/context/batch settings invalidates a tuning contract without changing artifact identity.

The manifests preserve unknown fields as `null`. Qwen4 context length and lookup-table content were not pinned in its captured baseline; Inkling has no independent lookup-table asset in the recorded configuration. Neither manifest asserts that `llm.asm` loads the model. Qwen4 measurements referenced by its golden are upstream `llama.cpp` only.

## Validation

- `python3 scripts/test_model_fingerprint.py` — 6 passed, including schema validation, stable canonical digests, and model/runtime invalidation boundaries.
- JSON parsing of schema and both manifests passed.
- `git diff --check` passed.
- `make docs-check` remains subject to the nine previously documented missing historical/build evidence links; this change adds no references to those paths.

## Evidence

- [Qwen4 fingerprint](evidence/2026-12-08-p4-2-model-fingerprint-qwen4.json)
- [Inkling fingerprint](evidence/2026-12-08-p4-2-model-fingerprint-inkling.json)
- [P4.2 contract](../formats/model-fingerprint-v1.md)
- [P4.2 schema](../formats/model-fingerprint-v1.schema.json)
- [P4.2 test](../../scripts/test_model_fingerprint.py)

## Next eligible atomic task

P4.3 capability filtering can begin independently at the contract/test layer, but runtime acceptance criteria must remain blocked for unsupported `llm.asm` model backends. Continue the P0 runtime and safety prerequisites before calibration or tuning.
