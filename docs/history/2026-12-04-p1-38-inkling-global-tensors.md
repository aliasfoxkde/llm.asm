# P1.38 exact global tensor mapping

- **Date:** 2026-12-04
- **Status:** complete; metadata mapping only.
- **Input:** the pinned T5500 GGUF header inventory captured and cross-checked in P1.24; no tensor payload read.
- **Source:** llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`, [Inkling2 loader and graph](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp).

Mapped all five non-layer records to the source loader roles: `output.weight` (Q5_K, 318,422,016 bytes), `output_norm.weight` (F32), `output_res_query.weight` (F32), `token_embd.weight` (BF16, 926,318,592 bytes), and `token_embd_norm.weight` (F32). The machine-readable contract records exact shape, rank, GGML type ID/name, absolute/relative offsets, byte size, source role, and source location for each. Its checker compares each field to the full P1.24 pinned inventory and fails on missing, extra, or mutated records. Runtime support remains explicitly false.

## Verification

- `python3 scripts/test_inkling_execution_contract.py` — 6 tests passed, including missing family/global records, layer coverage, global metadata mutation, and runtime-claim rejection.
- `python3 scripts/check_inkling_execution_contract.py docs/history/evidence/2026-12-04-p1-38-full-execution-contract.json docs/history/evidence/2026-12-04-p1-24-inkling-full-inventory-summary.json docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json` — PASS: 40 families / 699 layer tensors, five global records mapped.
- `make docs-check` — passed; `git diff --check` — passed.

## Next atomic task

**P1.39 — Join every per-layer family/layer entry in the execution contract to its exact pinned tensor metadata record (shape, type, offsets, byte size) and verify complete 704-record one-to-one coverage.** Metadata-only; do not enable runtime loading or inference.
