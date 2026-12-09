# P1.336 — Layer-0 K projection CPU parity

## Result

Composed the existing baseline-safe assembly Q8_K packer with the checked Q5_K row-range matvec over `blk.0.attn_k.weight`. All eight captured input tokens were quantized and projected across 1,024 rows, for 8,192 outputs total. Assembly matches the independent C oracle exactly; the maximum absolute error against pinned upstream output is `9.5367431640625e-6`, below the fixed `0.005` tolerance. All eight assembly Q8_K payloads match the independent GGML-compatible Python packer byte-for-byte. The final-token activation and Q8 hashes match P1.174.

## Evidence

- [Validation JSON](evidence/2026-12-07-p1-336-validation.json)
- [P1.335 upstream capture](evidence/2026-12-07-p1-335-layer0-k-projection.tsv.gz)
- Q5_K tensor payload hash: `d31e2abb8838e2cc34ad248fd05886667c488c244cab4512acc4aaaae6ae6639`.
- `make test-q5-matvec test-q8-k-quantizer` passed, including no-VEX/AVX ISA checks.
- `make test-inkling-layer0-k-projection INKLING_K_WEIGHT_PAYLOAD=build/p1-336-attn-k-weight.bin` passed.

## Boundary

This is bounded CPU operator parity against captured upstream callbacks. It adds no graph scheduler, complete layer-0 attention, full runtime, GPU execution or performance claim.

## Next task

P1.337 — audit the V projection input, SWA normalization/control branch and capture contract.
