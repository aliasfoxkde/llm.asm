# P1.111 IQ3_S parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone Python/C bitwise parity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 remains pinned from P1.83, not recomputed.
- **Inventory:** one type-21 tensor, `blk.9.ffn_gate_up_exps.weight`, with 291,962,880 payload bytes; exact range derives from P1.105's header inventory.
- **Validation:** the immutable HTTP 206 range passed independent Python and compiled C source-formula decoders bitwise. Only hashes and metadata were retained.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-111-iq3-s-iq3xxs-actual-tensors.json), [range output](evidence/2026-12-04-p1-111-iq3-s-iq3xxs-progress.txt), [regression](evidence/2026-12-04-p1-111-iq3-s-iq3xxs-regression.txt), [verifier](../../scripts/verify_iq3_s_iq3xxs_inventory.py).
- **Regression:** 89 GGUF tests, three verifier tests and three coverage-audit tests passed.
- **Limits:** this task establishes decoder parity, not generic-reader parity or full Inkling conversion/runtime, adapter/quality, performance or GPU support.

## Next atomic task

**P1.112 — validate all 57 BF16 tensors in the IQ3_XXS artifact variant through `GGUF.read_f32`, matching direct little-endian BF16 expansion.**
