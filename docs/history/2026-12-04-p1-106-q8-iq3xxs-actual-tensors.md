# P1.106 Q8_0 parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for actual payload and generic-reader parity against the compiled source-formula oracle.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes. Whole-file SHA256 remains pinned from P1.83, not recomputed.
- **Inventory:** five type-8 tensors total 12,533,760 bytes; exact ranges are in the [filtered metadata](evidence/2026-12-04-p1-106-q8-iq3xxs-inventory.json), derived from P1.105's exact header.
- **Validation:** immutable HTTP 206 ranges were read sequentially in bounded block chunks. `GGUF.read_f32` and the compiled upstream-formula C oracle matched bitwise for all five tensors. No payloads were persisted.
- **Evidence:** [per-tensor hashes](evidence/2026-12-04-p1-106-q8-iq3xxs-actual-tensors.json), [range output](evidence/2026-12-04-p1-106-q8-iq3xxs-progress.txt), [regression](evidence/2026-12-04-p1-106-q8-iq3xxs-regression.txt), [verifier](../../scripts/verify_q8_0_iq3xxs_inventory.py).
- **Regression:** 89 GGUF tests and two verifier tests passed.
- **Limits:** tensor parity does not establish Inkling conversion/runtime, adapter/quality, performance or GPU support.

## Next atomic task

**P1.107 — validate all 21 Q4_K tensors in the IQ3_XXS artifact variant against the standalone source-formula oracle.**
