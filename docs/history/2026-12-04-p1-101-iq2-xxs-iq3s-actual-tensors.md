# P1.101 IQ2_XXS parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C bitwise parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest and was not recomputed during this range pass.
- **Inventory:** six type-16 expert tensors total 1,051,066,368 bytes / 15,925,248 blocks; exact ranges are in the [filtered inventory](evidence/2026-12-04-p1-101-iq2-xxs-iq3s-inventory.json).
- **Validation:** immutable HTTP 206 ranges were streamed sequentially in 16,384-block chunks through independent Python and compiled C decoders. Outputs matched bitwise; no payloads were persisted. See [per-tensor hashes](evidence/2026-12-04-p1-101-iq2-xxs-iq3s-actual-tensors.json).
- **Regression:** two deterministic verifier tests passed. See [captured output](evidence/2026-12-04-p1-101-iq2-xxs-iq3s-regression.txt).
- **Limits:** actual decoder parity does not establish generic-reader parity, converter, inference, adapter/quality, performance or GPU support.

## Next atomic task

**P1.102 — validate all six IQ3_S-variant IQ2_XXS tensors through `GGUF.read_f32`, matching P1.101 hashes.**
