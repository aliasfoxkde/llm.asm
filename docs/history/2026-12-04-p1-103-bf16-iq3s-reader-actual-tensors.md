# P1.103 BF16 reader parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for generic-reader parity against direct bit expansion.
- **Artifact:** official `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest and was not recomputed for this range pass.
- **Inventory:** all 57 type-30 tensors total 972,619,776 bytes; exact ranges are in the [filtered inventory](evidence/2026-12-04-p1-103-bf16-iq3s-inventory.json).
- **Validation:** immutable HTTP 206 tensor ranges were streamed sequentially in chunks of at most 65,536 values. `GGUF.read_f32` outputs matched direct little-endian BF16-to-F32 high-word expansion bitwise. Only hashes and metadata were retained; the 926,318,592-byte embedding tensor was processed in bounded chunks.
- **Evidence:** [per-tensor results](evidence/2026-12-04-p1-103-bf16-iq3s-reader-actual-tensors.json), [regression output](evidence/2026-12-04-p1-103-bf16-iq3s-regression.txt), [verifier](../../scripts/verify_bf16_iq3s_reader_inventory.py).
- **Regression:** 89 GGUF tests and two synthetic verifier tests passed.
- **Limits:** reader parity does not establish Inkling conversion, inference, adapter/quality, performance or GPU support.

## Next atomic task

**P1.104 — audit the updated two-artifact coverage matrix and choose the next supported actual-parity gap; preserve converter and hardware gates.**
