# P1.112 BF16 reader parity in the IQ3_XXS artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against direct BF16 expansion.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 10,608,205,952 bytes; whole-file SHA256 is pinned, not recomputed.
- **Validation:** all 57 type-30 tensors (972,619,776 bytes) passed `GGUF.read_f32` bitwise against direct little-endian BF16 high-word expansion. Each immutable HTTP range returned 206 with the expected content range. Payloads were streamed in 65,536-element chunks and discarded; only per-tensor hashes and metadata remain.
- **Evidence:** [per-tensor hashes](evidence/2026-12-04-p1-112-bf16-iq3xxs-reader-actual-tensors.json), [range output](evidence/2026-12-04-p1-112-bf16-iq3xxs-reader-progress.txt), [regression](evidence/2026-12-04-p1-112-bf16-iq3xxs-reader-regression.txt), [verifier](../../scripts/verify_bf16_iq3xxs_reader_inventory.py), [tests](../../scripts/test_verify_bf16_iq3xxs_reader_inventory.py).
- **Limits:** validates BF16 reader behavior only; it does not establish Inkling converter/runtime, adapter application, inference quality, performance, or GPU support.

## Next atomic task

**P1.113 — validate all 478 F32 tensors in the IQ3_XXS artifact through the generic reader against direct little-endian identity.**
