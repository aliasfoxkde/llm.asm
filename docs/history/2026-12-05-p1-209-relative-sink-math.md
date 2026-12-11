# P1.209 — Validate relative-table and sink projection arithmetic

- **Status:** complete for the table matmul and sink projection slices.
- **Date:** 2026-12-05.
- **Source:** pinned llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- **Model:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- **Execution:** CPU only, one thread, `n_gpu_layers=0`, fixed eight-token prompt.

## Result

Validated the final-token values for each captured layer-11 core visit. The relative-table reference uses the exact padded F32 model bias `[16,1025]` and the matching Rcur output, accumulating in F64 before F32 output rounding. The sink reference uses the hash-verified BF16 `[2304,24]` source matrix and rounds each captured F32 activation to BF16 with pinned GGML round-to-nearest-even before independent accumulation.

| Visit slot | Relative-table max error (`24×1025`) | Sink projection max error (`24`) |
|---:|---:|---:|
| 11 | `4.768372e-7` | `9.536743e-7` |
| 29 | `9.536743e-7` | `9.536743e-7` |
| 41 | `4.768372e-7` | `9.536743e-7` |

The table comparison tolerance is `1e-4`; sink tolerance is `2e-4`. Model and payload SHA256 values are in the validation JSON. This validates the two matrix operations only.

## Evidence and validation

- [Three-visit validation JSON](evidence/2026-12-05-p1-209-relative-sink-validation.json)
- Inputs are the P1.208 compressed [relative-table captures](evidence/2026-12-05-p1-208-relative-table-pass0.tsv.gz) and [sink captures](evidence/2026-12-05-p1-208-sink-pass0.tsv.gz), plus the P1.206 Rcur callbacks.
- [Focused test output](evidence/2026-12-05-p1-209-tests.txt): `python3 scripts/test_verify_inkling_relative_sink_math.py` — 1 passed.
- `python3 -m py_compile scripts/verify_inkling_relative_sink_math.py scripts/test_verify_inkling_relative_sink_math.py` — passed.
- [Documentation checks](evidence/2026-12-05-p1-209-docs-check.txt): `make docs-check` — passed.

## Boundary

The broadcast subtraction `table - sink` has not yet been captured or validated. Relative-bias attention, sink normalization, softmax, QK attention, QKV gating, full graph execution, runtime, adapter, quality, or performance behavior is not claimed. GPU, Volta, and hybrid-scheduling gates remain closed.

**Next atomic work:** P1.210 — capture the layer-11 broadcast subtraction node for visits 11/29/41 and verify each final-token value against the P1.209 table and sink outputs.
