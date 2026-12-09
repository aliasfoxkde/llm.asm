# P1.95 IQ1_S parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C parity; generic-reader parity through this variant is P1.96.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest, not recomputed in this range pass.
- **Inventory:** three IQ1_S type-19 expert tensors total 398,131,200 bytes; exact records are in [filtered inventory](evidence/2026-12-04-p1-95-iq1-s-iq3s-inventory.json).
- **Validation:** exact immutable ranges passed Python/C bitwise parity sequentially in 16,384-block chunks, covering 7,962,624 blocks. Payloads were not persisted. See [per-tensor hashes](evidence/2026-12-04-p1-95-iq1-s-iq3s-actual-tensors.json) and [range record](evidence/2026-12-04-p1-95-iq1-s-iq3s-actual-tensors.txt).
- **Regression:** 89 GGUF tests and 2 verifier tests passed. See [captured output](evidence/2026-12-04-p1-95-iq1-s-iq3s-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim.

## Next atomic task

**P1.96 — validate these three IQ3_S-variant IQ1_S tensors through `GGUF.read_f32`, matching P1.95 hashes.**
