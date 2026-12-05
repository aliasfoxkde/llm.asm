# P1.102 IQ2_XXS reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader hash parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest and was not recomputed during this range pass.
- **Validation:** all six type-16 tensors (1,051,066,368 bytes / 15,925,248 blocks) were streamed sequentially in 16,384-block chunks through `GGUF.read_f32`. Payload and decoded-F32 hashes match P1.101; hashes and metadata only were retained.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-102-iq2-xxs-iq3s-reader-actual-tensors.json), [regression output](evidence/2026-12-04-p1-102-iq2-xxs-iq3s-reader-regression.txt), [reader verifier](../../scripts/verify_iq2_xxs_iq3s_reader_inventory.py).
- **Regression:** 89 GGUF reader tests and one verifier unit test passed.
- **Limits:** reader parity does not establish full Inkling conversion, inference, adapter/quality, performance or GPU support.

## Next atomic task

**P1.103 — validate actual BF16 tensors in the IQ3_S artifact through `GGUF.read_f32` against a direct bit expansion oracle; retain hashes only.**
