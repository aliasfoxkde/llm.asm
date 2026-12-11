# P1.91 actual IQ4_XS parity in the IQ3_S artifact variant

- **Date:** 2026-12-04
- **Status:** complete for standalone decoder parity; generic-reader parity through this variant is P1.92.
- **Artifact:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, immutable revision `f0da1097633dd7c2f5733e4077cff861be122245`, size 11,425,259,648 bytes. Whole-file SHA256 is pinned from the manifest and was not recomputed during this range pass.
- **Inventory:** the checked-in 704-record IQ3_S inventory identifies ten type-23 tensors totaling 30,081,024 bytes. See [filtered inventory](evidence/2026-12-04-p1-91-iq4-xs-iq3s-inventory.json).
- **Validation:** exact immutable HTTP 206 ranges were fetched sequentially in 16,384-block chunks. Python and compiled C decoder outputs match bitwise for all ten tensors / 221,184 blocks. Only hashes and metadata were retained; payloads were not persisted. See [per-tensor result](evidence/2026-12-04-p1-91-iq4-xs-iq3s-actual-tensors.json) and [range record](evidence/2026-12-04-p1-91-iq4-xs-iq3s-actual-tensors.txt).
- **Regression:** 89 GGUF decoder/reader tests and 2 verifier tests passed. See [captured output](evidence/2026-12-04-p1-91-iq4-xs-iq3s-regression.txt).
- **Limit:** no converter, inference, adapter/quality, performance or GPU claim.

## Next atomic task

**P1.92 — validate the ten IQ3_S-variant IQ4_XS tensors through `GGUF.read_f32`, matching P1.91 payload/output hashes.**
