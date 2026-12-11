# P1.404 — Layer-2 to layer-3 attention bridge

The T5500 CPU trace ties layer-3 current state to P1.403 `l_out-2` bitwise and captures mixer state/query, score/probability stages, weighted output, normalization weights and Q/K/V projection inputs. The current-state RMSNorm max error is `1.91e-6`; raw score dot error is `1.68e-4` absolute and `1.43e-6` relative; softmax error is `2.24e-8`; weighted state mix is exact; Q/K/V normalized projection inputs differ by at most `9.54e-7`.

- [Validation](evidence/2026-12-07-p1-404-validation.json), [compressed capture](evidence/2026-12-07-p1-404-attention-bridge.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-404-t5500-state.txt).
- Reproduce with `make test-inkling-layer3-attention-bridge`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_attention_bridge_capture.cpp) and [validator](../../scripts/verify_inkling_layer3_attention_bridge.py).

The score check uses relative error because the source-ordered scalar accumulation and GGML's row reduction have different summation order; the maximum relative discrepancy is `1.43e-6`. Evidence is fixed-prompt CPU graph validation only, not quantized projection, generation, GPU or throughput evidence.
