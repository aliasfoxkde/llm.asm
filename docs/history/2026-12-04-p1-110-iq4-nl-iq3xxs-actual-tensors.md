# P1.110 IQ4_NL parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C bitwise parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 is pinned from P1.83, not recomputed.
- **Inventory:** all 18 type-20 tensors total 3,439,853,568 bytes; exact ranges derive from P1.105's header metadata.
- **Validation:** sequential immutable HTTP 206 ranges were streamed in bounded chunks through independent Python and compiled C source-formula decoders. All outputs matched bitwise. Per-tensor hash checkpoints were kept during the run and removed after the complete evidence file was written; no payloads were persisted.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-110-iq4-nl-iq3xxs-actual-tensors.json), [range output](evidence/2026-12-04-p1-110-iq4-nl-iq3xxs-progress.txt), [regression](evidence/2026-12-04-p1-110-iq4-nl-iq3xxs-regression.txt), [verifier](../../scripts/verify_iq4_nl_iq3xxs_inventory.py).
- **Regression:** 89 GGUF tests, three verifier tests, and three coverage-audit tests passed.
- **Limits:** this establishes decoder parity only; full Inkling conversion/runtime, adapter/quality, performance and GPU support remain unvalidated.

## Next atomic task

**P1.111 — validate the single IQ3_S tensor in the IQ3_XXS artifact variant against the standalone source-formula oracle.**
