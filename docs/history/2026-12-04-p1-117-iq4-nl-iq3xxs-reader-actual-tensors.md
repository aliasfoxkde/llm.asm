# P1.117 IQ4_NL reader parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against P1.110 standalone Python/C evidence.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 remains pinned, not recomputed.
- **Validation:** all 18 type-20 tensors (3,439,853,568 bytes) passed `GGUF.read_f32`. Payload hashes match P1.110, and generic-reader F32 hashes match independent standalone Python/C hashes. Exact HTTP 206 ranges; 65,536-block chunks; payloads discarded.
- **Evidence:** [per-tensor hashes](evidence/2026-12-04-p1-117-iq4-nl-iq3xxs-reader-actual-tensors.json), [range output](evidence/2026-12-04-p1-117-iq4-nl-iq3xxs-reader-progress.txt), [regression](evidence/2026-12-04-p1-117-iq4-nl-iq3xxs-reader-regression.txt), [verifier](../../scripts/verify_iq4_nl_iq3xxs_reader_inventory.py), [tests](../../scripts/test_verify_iq4_nl_iq3xxs_reader_inventory.py).
- **Limits:** validates IQ4_NL generic-reader behavior only; no Inkling converter/runtime, adapter, quality, performance or GPU claim.

## Next atomic task

**P1.118 — validate the single IQ3_S tensor in the IQ3_XXS artifact through `GGUF.read_f32`, matching P1.111 standalone-oracle decoded hash.**
