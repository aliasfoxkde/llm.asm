# P1.333 — Layer-0 Q projection through baseline-safe CPU kernels

## Result

Composed the existing baseline-safe assembly Q8_K activation packer with the checked Q4_K row-range projection API, then validated the full pinned layer-0 Q projection for all eight prompt tokens. The 3,072 output rows per token (24,576 scalar outputs total) match the pinned upstream CPU callback within `9.5367431640625e-6`; assembly and independent C oracle outputs are identical. Each assembly-packed Q8_K activation matches the independent GGML-compatible Python packer byte-for-byte. The final-token activation and Q8_K payload hashes also match P1.178.

No new arithmetic kernel was duplicated: P1.178 had already established the shared Q4_K row operator across all graph uses. This task supplies the full multi-token integration proof for the selected layer-0 projection and a repeatable Make target.

## Pinned inputs and execution

- Model: official IQ3_S Inkling GGUF, SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Tensor: `blk.0.attn_q.weight`, Q4_K `[2304,3072]`, 3,981,312 bytes, payload SHA-256 `9a78c04b0b7bc1380e326d150979896c895a5e7cbd399979ea88bdb655b24d30`.
- The model file hash and payload were verified on T5500 (`192.168.0.203`); only this bounded tensor payload was copied to ignored build storage for the local CPU harness. The full model was not copied.
- T5500 at the check: GPU0 was already occupied at 14,855 MiB / 0%; GPU1 was idle at 0 MiB / 0%. No GPU compute was launched.

## Validation

- [Validation JSON](evidence/2026-12-07-p1-333-validation.json)
- [T5500 model and GPU state evidence](evidence/2026-12-07-p1-333-t5500-state.json)
- [P1.332 input/output fixture](evidence/2026-12-07-p1-332-layer0-q-projection.tsv.gz)
- `make test-q4-k-runtime test-q8-k-quantizer` — passed; ISA audit found no VEX/AVX instructions in the Q4 runtime or Q8 quantizer binary.
- `make test-inkling-layer0-q-projection INKLING_Q4_WEIGHT_PAYLOAD=build/p1-333-attn-q-weight.bin INKLING_Q_PROJECTION_OUT=docs/history/evidence/2026-12-07-p1-333-validation.json` — passed across all 24,576 outputs.
- Ruff, Python byte-compilation and `git diff --check` — passed.

## Boundary

This is CPU operator composition against an upstream callback fixture. It does not add Inkling graph dispatch, complete layer-0 attention, a full inference runtime, GPU execution, or a performance claim. The model's other layer-0 operators remain open.

## Next task

P1.334 — audit the layer-0 K projection source ancestry and capture contract before extending the same bounded CPU validation pattern.
