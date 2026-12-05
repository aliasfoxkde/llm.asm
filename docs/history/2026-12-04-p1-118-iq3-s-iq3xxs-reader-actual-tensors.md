# P1.118 IQ3_S reader parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against P1.111 standalone Python/C evidence.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 remains pinned, not recomputed.
- **Validation:** the single type-21 tensor (291,962,880 bytes) passed `GGUF.read_f32`; payload and decoded F32 hashes match P1.111. Exact HTTP 206 range; 16,384-block chunks; payload discarded. Across both artifacts all five actual IQ3_S tensors now pass reader parity.
- **Evidence:** [per-tensor hashes](evidence/2026-12-04-p1-118-iq3-s-iq3xxs-reader-actual-tensors.json), [range output](evidence/2026-12-04-p1-118-iq3-s-iq3xxs-reader-progress.txt), [regression](evidence/2026-12-04-p1-118-iq3-s-iq3xxs-reader-regression.txt), [verifier](../../scripts/verify_iq3_s_iq3xxs_reader_inventory.py), [tests](../../scripts/test_verify_iq3_s_iq3xxs_reader_inventory.py).
- **Limits:** validates IQ3_S generic-reader behavior only; no Inkling converter/runtime, adapter, quality, performance or GPU claim.

## Next atomic task

**P1.119 — reconcile actual-reader coverage across both pinned artifacts and document the source-backed Q2_0 architecture gate and unblock condition.**
