# P1.97 IQ2_S parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C parity; reader parity through this variant is P1.98.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest, not recomputed during this range pass.
- **Inventory:** three IQ2_S type-22 expert tensors total 652,935,168 bytes; exact offsets are in [filtered inventory](evidence/2026-12-04-p1-97-iq2-s-iq3s-inventory.json).
- **Validation:** strict immutable HTTP 206 ranges streamed sequentially in 16,384-block chunks. Python/C output matched bitwise across 7,962,624 blocks. Payloads were not persisted. See [per-tensor hashes](evidence/2026-12-04-p1-97-iq2-s-iq3s-actual-tensors.json) and [range record](evidence/2026-12-04-p1-97-iq2-s-iq3s-actual-tensors.txt).
- **Regression:** 89 GGUF tests and 2 verifier tests passed. See [captured output](evidence/2026-12-04-p1-97-iq2-s-iq3s-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim.

## Next atomic task

**P1.98 — validate these three IQ3_S-variant IQ2_S tensors through `GGUF.read_f32`, matching P1.97 hashes.**
