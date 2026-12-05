# P1.109 Q6_K parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C bitwise parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 remains pinned from P1.83, not recomputed.
- **Inventory:** all 29 type-14 tensors total 106,444,800 bytes; exact ranges derive from P1.105's header metadata.
- **Validation:** sequential immutable HTTP 206 ranges passed the independent Python decoder and compiled upstream-formula C oracle bitwise. Only hashes and metadata were retained.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-109-q6-k-iq3xxs-actual-tensors.json), [range output](evidence/2026-12-04-p1-109-q6-k-iq3xxs-progress.txt), [regression](evidence/2026-12-04-p1-109-q6-k-iq3xxs-regression.txt), [verifier](../../scripts/verify_q6_k_iq3xxs_inventory.py).
- **Regression:** 89 GGUF tests, three Q6_K verifier tests and three coverage-audit tests passed.
- **Limits:** decoder parity does not establish full Inkling conversion/runtime, adapter/quality, performance or GPU support.

## Next atomic task

**P1.110 — validate all 18 IQ4_NL tensors in the IQ3_XXS artifact variant against the standalone source-formula oracle.**
