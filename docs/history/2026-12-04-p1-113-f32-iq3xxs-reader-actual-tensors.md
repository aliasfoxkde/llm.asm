# P1.113 F32 reader parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against direct F32 identity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 is pinned, not recomputed.
- **Validation:** all 478 type-0 tensors (147,523,584 bytes) passed `GGUF.read_f32` bitwise against direct little-endian F32 identity. Exact HTTP 206 ranges matched the pinned file size. Payloads were streamed in 65,536-element chunks, checkpointed per tensor and discarded; only hashes/metadata remain.
- **Evidence:** [per-tensor hashes](evidence/2026-12-04-p1-113-f32-iq3xxs-reader-actual-tensors.json), [range output](evidence/2026-12-04-p1-113-f32-iq3xxs-reader-progress.txt), [regression](evidence/2026-12-04-p1-113-f32-iq3xxs-reader-regression.txt), [documentation check](evidence/2026-12-04-p1-113-f32-iq3xxs-docs-check.txt), [verifier](../../scripts/verify_f32_iq3xxs_reader_inventory.py), [tests](../../scripts/test_verify_f32_iq3xxs_reader_inventory.py).
- **Limits:** validates F32 reader behavior only; it does not establish Inkling converter/runtime, adapter application, inference quality, performance or GPU support.

## Next atomic task

**P1.114 — validate the 21 Q4_K tensors in the IQ3_XXS artifact through `GGUF.read_f32`, matching P1.107 standalone-oracle decoded hashes.**
