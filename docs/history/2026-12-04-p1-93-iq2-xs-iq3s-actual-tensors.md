# P1.93 IQ2_XS parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C parity; generic-reader parity through this variant is P1.94.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest, not recomputed in this range pass.
- **Inventory:** two IQ2_XS type-17 expert tensors total 392,822,784 bytes; exact records are in [filtered inventory](evidence/2026-12-04-p1-93-iq2-xs-iq3s-inventory.json).
- **Validation:** exact immutable ranges passed Python/C bitwise parity sequentially in 16,384-block chunks, covering 5,308,416 blocks. Only hashes/metadata were retained; payloads were not persisted. See [per-tensor hashes](evidence/2026-12-04-p1-93-iq2-xs-iq3s-actual-tensors.json) and [range record](evidence/2026-12-04-p1-93-iq2-xs-iq3s-actual-tensors.txt).
- **Regression:** 89 GGUF tests and 2 verifier tests passed. See [captured output](evidence/2026-12-04-p1-93-iq2-xs-iq3s-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim.

## Next atomic task

**P1.94 — validate both IQ3_S-variant IQ2_XS tensors through `GGUF.read_f32`, matching P1.93 payload/output hashes.**
