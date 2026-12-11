# P1.24 — Full Inkling tensor-family metadata validation

- **Date:** 2026-12-04
- **Task ID:** P1.24
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Validate the complete header-only Inkling IQ3_S tensor inventory and architecture metadata against the pinned, independently cross-checked P1.19 inventory. No tensor payloads, inference, kernel, GPU, or benchmark.

## Implementation

Added [`scripts/check_inkling_full_inventory.py`](../../scripts/check_inkling_full_inventory.py). It checks model artifact identity/size against the pinned manifest, architecture and GGUF header metadata against the inventory baseline, loop/layer metadata against the pinned model config, and every tensor name, shape, rank, raw type ID/name, absolute/relative offset, and byte size. It reports global tensor count and per-family tensor/layer coverage. The source baseline itself was previously compared record-for-record with the pinned llama.cpp C API; this task performs no payload reads.

The validated artifact has 704 tensor records: 5 global records and 40 per-layer name families. The [summary JSON](evidence/2026-12-04-p1-24-inkling-full-inventory-summary.json) records counts and coverage. The checker compares the parsed candidate inventory to the checked-in golden inventory; both represent the pinned official IQ3_S artifact, and P0.13a/P1.19 document the independent upstream C API cross-check.

## Validation

- `python3 scripts/test_check_inkling_full_inventory.py` — 4 tests passed: full pinned inventory, missing/extra names, shape/type/offset mutations, and architecture/loop metadata mutations.
- `python3 scripts/check_inkling_full_inventory.py docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json docs/history/evidence/2026-12-04-inkling-model-manifest.json --out docs/history/evidence/2026-12-04-p1-24-inkling-full-inventory-summary.json` — passed, 704 tensors / 5 globals / 40 per-layer families.
- Checker SHA-256: `cc33c016071642d9de445fa8de4cee13eb1d1608f02d0596fc6cc014b94bf120`; tests SHA-256: `2f1b83e71f459cd284c20157ee5ce06c707423bd92931243bdda96fbfdbf0a7a`; summary SHA-256: `613a92c2df1f8542808ace2f20334a0a6e9f3e65f9ddf26779f1c68bb2ad6728`.

## Limits and next task

This proves metadata inventory consistency, not tensor decoding, full runtime mapping, model quality, or performance. The next bounded task is P1.25: specify one F32/BF16 source-to-destination conversion slice with exact byte-level conversion tests and a non-Inkling production regression guard; do not add runtime inference until P1.23/P1.24 semantics and the existing safety prerequisites are reviewed.
