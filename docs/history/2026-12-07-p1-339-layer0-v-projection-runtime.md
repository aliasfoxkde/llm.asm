# P1.339 — Layer-0 V projection CPU parity

## Result

Composed the baseline-safe assembly Q8_K packer with the typed Q5_K row-range matvec for `blk.0.attn_v.weight`. All eight captured inputs were projected across 1,024 rows (8,192 outputs). Assembly matches the independent C oracle exactly; maximum absolute error against the pinned upstream CPU output is `8.106231689453125e-6`, below the fixed `0.005` tolerance. All eight Q8_K payloads match the independent GGML-compatible Python packer byte-for-byte. The final-token activation, packed payload and upstream projection agree with P1.174.

## Evidence

- [Validation JSON](evidence/2026-12-07-p1-339-validation.json)
- [P1.338 upstream capture](evidence/2026-12-07-p1-338-layer0-v-projection.tsv.gz)
- Q5_K tensor payload SHA-256: `e57af3bd391905101ff8ca6d6d1b3ab6c81f1fb631e5fcd9d451322c74f74bd5`.
- `make test-q5-matvec test-q8-k-quantizer` and `make test-inkling-layer0-v-projection INKLING_V_WEIGHT_PAYLOAD=build/p1-339-attn-v-weight.bin` passed.

## Boundary

This is bounded CPU operator parity against the captured upstream callback. No graph runtime, GPU execution or performance claim is established.
