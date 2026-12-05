# P1.39 complete per-record execution contract

- **Date:** 2026-12-04
- **Status:** complete for metadata coverage; runtime remains unsupported.
- **Input:** P1.24 pinned full GGUF tensor inventory (metadata only).

Extended the source-backed graph contract with every layer tensor’s exact GGUF name, shape/rank, type ID/name, absolute and data-relative offset, and byte size. The validator joins all 699 layer records and five global records against the pinned inventory, checks family assignment and one-to-one coverage, and requires a total of 704. The machine-readable [complete contract](evidence/2026-12-04-p1-39-full-tensor-contract.json) contains no tensor payload data and asserts `runtime_executable: false`.

## Verification

- `python3 scripts/test_inkling_execution_contract.py` — 8 tests passed, including missing/duplicate family/global coverage, mutated layer/global metadata, and runtime-claim rejection.
- `python3 scripts/check_inkling_execution_contract.py docs/history/evidence/2026-12-04-p1-39-full-tensor-contract.json docs/history/evidence/2026-12-04-p1-24-inkling-full-inventory-summary.json docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json` — PASS: 40 families, 699 layer tensors, five global records, 704 exact records.
- `make docs-check` — passed; `git diff --check` — passed.

## Limits and next task

This is a metadata/graph contract, not a runtime load plan or performance/quality result. The remaining 155 quantized layer tensors across 11 GGML formats have no supported `llm.asm` decoder. Next select one bounded, source-oracle-backed decoder slice; retain the unsupported-runtime gate until tokenizer, adapter, graph, and end-to-end parity/quality requirements are met.
