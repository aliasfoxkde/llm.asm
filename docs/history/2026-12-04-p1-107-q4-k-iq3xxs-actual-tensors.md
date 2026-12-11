# P1.107 Q4_K parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C bitwise parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 is pinned from P1.83, not recomputed.
- **Inventory:** all 21 type-12 tensors total 75,644,928 bytes. Ranges derive from the exact P1.105 header inventory.
- **Validation:** sequential immutable HTTP 206 ranges passed the independent Python decoder and compiled upstream-formula C oracle bitwise. Only hashes and metadata were retained.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-107-q4-k-iq3xxs-actual-tensors.json), [range output](evidence/2026-12-04-p1-107-q4-k-iq3xxs-progress.txt), [regression](evidence/2026-12-04-p1-107-q4-k-iq3xxs-regression.txt), [verifier](../../scripts/verify_q4_k_iq3xxs_inventory.py).
- **Regression:** 89 GGUF tests, three Q4_K verifier tests, and three coverage-audit tests passed.
- **Limits:** this task establishes decoder parity, not generic-reader parity or Inkling conversion/runtime, adapter/quality, performance or GPU support.

## Next atomic task

**P1.108 — validate all 29 Q5_K tensors in the IQ3_XXS artifact variant against the standalone source-formula oracle.**
