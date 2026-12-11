# P1.99 IQ3_XXS parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C parity; generic-reader parity through this variant is P1.100.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 remains pinned from the manifest and was not recomputed during this range pass.
- **Inventory:** six type-18 expert tensors total 1,560,674,304 bytes; exact ranges are recorded in [filtered inventory](evidence/2026-12-04-p1-99-iq3-xxs-iq3s-inventory.json).
- **Validation:** strict immutable HTTP 206 ranges streamed sequentially in 16,384-block chunks. Python/C decoded values matched bitwise across 15,925,248 blocks. No payloads were persisted. See [per-tensor hashes](evidence/2026-12-04-p1-99-iq3-xxs-iq3s-actual-tensors.json) and [range record](evidence/2026-12-04-p1-99-iq3-xxs-iq3s-actual-tensors.txt).
- **Regression:** 89 GGUF tests and 3 verifier tests passed. See [captured output](evidence/2026-12-04-p1-99-iq3-xxs-iq3s-regression.txt).
- **Limits:** no converter, inference, adapter/quality, performance or GPU claim.

## Next atomic task

**P1.100 — validate all six IQ3_S-variant IQ3_XXS tensors through `GGUF.read_f32`, matching P1.99 hashes.**
