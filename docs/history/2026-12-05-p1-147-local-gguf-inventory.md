# P1.147 Local IQ3_S GGUF inventory sweep

- **Date:** 2026-12-05
- **Result:** the local generic GGUF header parser matched every tensor name, shape, raw type ID, absolute offset and byte size against the pinned 704-record IQ3_S inventory. Reader dimensions are reversed relative to the source runtime inventory; the comparison accounts for that representation.
- **Coverage cross-check:** the P1.90 audit reports complete actual-decode and generic-reader parity for all 15 source type IDs (704 total tensors). P1.147 revalidates that audit's per-type counts/completion flags against the local source inventory.
- **Validation:** five deterministic mutations pass, covering missing tensors, offset drift, wrong full-file identity and incomplete type coverage. Local CLI header sweep passes; Python compilation and [docs checks](evidence/2026-12-05-p1-147-docs-check.txt) pass. No tensor payload data was read or decoded by this sweep.
- **Evidence:** [machine-readable sweep](evidence/2026-12-05-p1-147-local-gguf-inventory-sweep.json), [test log](evidence/2026-12-05-p1-147-inventory-tests.txt), [P1.90 reader/oracle coverage audit](evidence/2026-12-05-p1-90-quant-coverage-refresh.json), [validator](../../scripts/verify_inkling_gguf_inventory.py), [tests](../../scripts/test_verify_inkling_gguf_inventory.py).
- **Boundary:** P1.147 validates the tensor table, not Inkling graph execution. The repository's Qwen3 converter guard and runtime support remain unchanged.
- **Next:** P1.148 — run the complete local generic GGUF reader over all 704 tensors and compare decoded outputs against the existing per-tensor hashes, using bounded tensor-at-a-time memory and retaining only hashes.
