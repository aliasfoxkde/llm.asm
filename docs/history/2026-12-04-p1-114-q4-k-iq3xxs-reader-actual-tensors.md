# P1.114 Q4_K reader parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against P1.107 standalone Python/C evidence.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 remains pinned, not recomputed.
- **Validation:** all 21 type-12 tensors (75,644,928 bytes) passed `GGUF.read_f32`. Per-tensor payload hashes match P1.107, and generic-reader F32 hashes match the independent standalone Python/C decoder hashes. Exact HTTP 206 ranges were checked; bounded 16,384-block chunks; payloads discarded.
- **Evidence:** [per-tensor hashes](evidence/2026-12-04-p1-114-q4-k-iq3xxs-reader-actual-tensors.json), [range output](evidence/2026-12-04-p1-114-q4-k-iq3xxs-reader-progress.txt), [regression](evidence/2026-12-04-p1-114-q4-k-iq3xxs-reader-regression.txt), [verifier](../../scripts/verify_q4_k_iq3xxs_reader_inventory.py), [tests](../../scripts/test_verify_q4_k_iq3xxs_reader_inventory.py).
- **Limits:** validates Q4_K generic-reader behavior only; it does not establish Inkling converter/runtime, adapter application, inference quality, performance or GPU support.

## Next atomic task

**P1.115 — validate all 29 Q5_K tensors in the IQ3_XXS artifact through `GGUF.read_f32`, matching P1.108 standalone-oracle decoded hashes.**
