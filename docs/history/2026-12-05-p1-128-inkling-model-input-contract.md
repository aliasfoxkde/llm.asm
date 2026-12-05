# P1.128 Inkling model input contract

- **Date:** 2026-12-05
- **Status:** complete for a non-executable metadata boundary only.
- **Change:** added `scripts/inkling_model_input_contract.py`, which binds the existing pinned runtime proposal to the model manifest and P1.124 tokenizer/template fixture. It checks architecture and model revision, GGUF candidate/hash, tokenizer/template file identities and hashes, fixture provenance flags, nonempty token IDs within the pinned 201,024-entry vocabulary, and the existing non-executable runtime status.
- **Output:** the generated contract preserves the token fixture IDs and asset hashes; it marks the template as syntax-checked but not rendered and forces `runtime_executable=false`. It is a metadata contract, not a converter or a tokenizer runtime.
- **Validation:** `python3 scripts/test_inkling_model_input_contract.py` — five tests passed. The CLI built the contract from the checked-in P1.23 schema proposal, pinned model manifest, and P1.124 fixture. `py_compile` passed; `make docs-check` passed.
- **Evidence:** [generated contract](evidence/2026-12-05-p1-128-inkling-model-input-contract.json), [builder](../../scripts/inkling_model_input_contract.py), [tests](../../scripts/test_inkling_model_input_contract.py), [P1.124 tokenizer fixture](evidence/2026-12-05-p1-124-tokenizer-fixture-validation.json), [P1.23 runtime proposal](evidence/2026-12-04-p1-23-inkling-runtime-schema-proposal.json).
- **Limitations:** no tokenizer asset was loaded by this builder; P1.124 previously verified those immutable asset hashes and plain-prompt IDs. The chat template has not been rendered. GGUF weights are not converted, no model inference or adapter execution exists, and GPU safety gates remain closed.

## Next

P1.129 — render the pinned Inkling chat template against an explicitly source-backed minimal context and capture the rendered prompt and token IDs; compare to upstream behavior before graph/runtime integration.
