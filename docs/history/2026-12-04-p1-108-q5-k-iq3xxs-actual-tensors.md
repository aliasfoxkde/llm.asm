# P1.108 Q5_K parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C bitwise parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 is pinned from P1.83, not recomputed.
- **Inventory:** all 29 type-13 tensors total 406,010,880 bytes; exact ranges are derived from P1.105's pinned header metadata.
- **Validation:** sequential immutable HTTP 206 ranges were decoded by independent Python and compiled C source-formula implementations. Outputs matched bitwise; only hashes and metadata were retained.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-108-q5-k-iq3xxs-actual-tensors.json), [range output](evidence/2026-12-04-p1-108-q5-k-iq3xxs-progress.txt), [regression](evidence/2026-12-04-p1-108-q5-k-iq3xxs-regression.txt), [verifier](../../scripts/verify_q5_k_iq3xxs_inventory.py).
- **Regression:** 89 GGUF tests, three Q5_K verifier tests, and three coverage-audit tests passed.
- **Limits:** this establishes decoder parity, not generic-reader parity or full Inkling conversion/runtime, adapter/quality, performance or GPU support.

## Next atomic task

**P1.109 — validate all 29 Q6_K tensors in the IQ3_XXS artifact variant against the standalone source-formula oracle.**
