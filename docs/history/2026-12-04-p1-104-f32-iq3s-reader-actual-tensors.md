# P1.104 F32 reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against direct little-endian identity.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest and was not recomputed in this range pass.
- **Inventory:** all 478 type-0 tensors total 147,523,584 bytes; exact ranges are in the [filtered inventory](evidence/2026-12-04-p1-104-f32-iq3s-inventory.json).
- **Validation:** immutable HTTP 206 ranges were read sequentially. The first attempt completed partial ranges, then hit a TLS handshake timeout; the verifier was hardened with a persistent HTTP session, bounded transient retry and per-tensor hash checkpoints. The completed run streamed bounded chunks and matched `GGUF.read_f32` bits with direct little-endian F32 interpretation for every tensor. Checkpoints were removed after final evidence was written.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-104-f32-iq3s-reader-actual-tensors.json), [complete progress log](evidence/2026-12-04-p1-104-f32-iq3s-progress.txt), [regression output](evidence/2026-12-04-p1-104-f32-iq3s-regression.txt), [verifier](../../scripts/verify_f32_iq3s_reader_inventory.py).
- **Regression:** 89 GGUF tests and two synthetic verifier tests passed.
- **Limits:** reader parity does not establish Inkling conversion, inference, adapter/quality, performance or GPU support. The three Q2_0 tensors remain behind the Qwen3-only converter architecture guard.

## Next atomic task

**P1.105 — capture exact tensor metadata for the IQ3_XXS artifact variant before streaming additional type payloads.**
