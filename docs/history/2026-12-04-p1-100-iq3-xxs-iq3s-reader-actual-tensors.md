# P1.100 IQ3_XXS reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader hash parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest and was not recomputed during this range pass.
- **Validation:** all six type-18 tensors (1,560,674,304 bytes / 15,925,248 blocks) were streamed sequentially in 16,384-block chunks through `GGUF.read_f32`. Payload and decoded-F32 hashes match P1.99; hashes and metadata only were retained.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-100-iq3-xxs-iq3s-reader-actual-tensors.json), [regression output](evidence/2026-12-04-p1-100-iq3-xxs-iq3s-reader-regression.txt), [reader verifier](../../scripts/verify_iq3_xxs_iq3s_reader_inventory.py).
- **Regression:** 89 GGUF reader tests and one verifier unit test passed.
- **Limits:** reader parity does not establish full Inkling conversion, inference, adapter/quality, performance or GPU support. T5500 connectivity and GPU safety gates remain unresolved.

## Next atomic task

**P1.101 — validate IQ2_XXS tensors in the IQ3_S artifact variant against the standalone decoder; retain hashes only.**
