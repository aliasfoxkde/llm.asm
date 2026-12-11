# P1.105 exact IQ3_XXS variant header inventory

- **Date:** 2026-12-04
- **Status:** complete for header-only metadata capture and per-type reconciliation.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, pinned size 10,608,205,952 bytes and whole-file SHA256 from P1.83. The whole-file hash was not recomputed.
- **Range:** exact bytes `0-11977855` (11,977,856 bytes) returned HTTP 206 and SHA256 `7f05c23c2604e70ab30dc7ee9d86e1da0d8820454608043a72a07a4f8d1c008b`, matching P1.83. This range ends at the GGUF data offset and includes no tensor payload.
- **Inventory:** the checked-in raw GGUF parser produced 704 unique names with shapes, raw type IDs, absolute and relative offsets, and byte sizes. All 15 per-type counts match P1.83/P1.90.
- **Evidence:** [metadata-only inventory](evidence/2026-12-04-p1-105-iq3-xxs-full-inventory.json), [validation output](evidence/2026-12-04-p1-105-iq3-xxs-header-validation.txt), [header inventory parser](../../scripts/inventory_iq3_xxs_header.py), [raw parser tests](../../scripts/test_gguf_raw_metadata_inventory.py).
- **Limits:** this is metadata validation only. The whole artifact hash remains pinned, not recomputed; no tensor payload or inference path was exercised.

## Next atomic task

**P1.106 — validate the five Q8_0 tensors in the IQ3_XXS artifact variant against the compiled source-formula oracle.**
