# P1.116 Q6_K reader parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against P1.109 standalone Python/C evidence.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 remains pinned, not recomputed.
- **Validation:** all 29 type-14 tensors (106,444,800 bytes) passed `GGUF.read_f32`. Per-tensor payload hashes match P1.109, and generic-reader F32 hashes match independent standalone Python/C decoder hashes. Exact HTTP 206 ranges; bounded 16,384-block chunks; payloads discarded.
- **Evidence:** [per-tensor hashes](evidence/2026-12-04-p1-116-q6-k-iq3xxs-reader-actual-tensors.json), [range output](evidence/2026-12-04-p1-116-q6-k-iq3xxs-reader-progress.txt), [regression](evidence/2026-12-04-p1-116-q6-k-iq3xxs-reader-regression.txt), [verifier](../../scripts/verify_q6_k_iq3xxs_reader_inventory.py), [tests](../../scripts/test_verify_q6_k_iq3xxs_reader_inventory.py).
- **Limits:** validates Q6_K generic-reader behavior only; no Inkling converter/runtime, adapter, quality, performance or GPU claim.

## Next atomic task

**P1.117 — validate all 18 IQ4_NL tensors in the IQ3_XXS artifact through `GGUF.read_f32`, matching P1.110 standalone-oracle decoded hashes.**
