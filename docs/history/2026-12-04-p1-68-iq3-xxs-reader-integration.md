# P1.68 IQ3_XXS generic GGUF reader integration

- **Date:** 2026-12-04
- **Status:** complete for generic `GGUF.read_f32` decoding; converter/runtime support and actual reader-path parity remain unvalidated.
- **Change:** `GGUF.read_f32` recognizes GGML type 18 and dispatches through the standalone IQ3_XXS decoder. It checks element divisibility, declared byte length with the existing less-than-64-byte alignment gap, and short reads. The converter's Qwen3-only architecture guard was not changed.
- **Focused tests:** three tests verify decoded fixture values and shape, alignment gap acceptance, invalid shape/length, and truncated payload rejection.
- **Regression:** 52 tests passed across existing GGUF readers, quantization decoders, conversion metadata, IQ3_XXS synthetic/oracle checks and streaming verifier tests. See [captured output](evidence/2026-12-04-p1-68-iq3-xxs-reader-regression.txt).
- **Limits:** no actual tensor passed through the generic reader in this task. No model conversion, inference, quality, performance, adapter, or GPU behavior is claimed.

## Next atomic task

**P1.69 — stream both actual pinned IQ3_XXS tensors through `GGUF.read_f32` in bounded chunks; compare payload and decoded F32 hashes against P1.67 and retain hashes/metadata only.**
