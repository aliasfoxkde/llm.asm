# P1.262 — Attention/state-to-FFN join audit

## Finding

P1.261 provides a deterministic C FFN branch from the normalized input captured at P1.226/P1.244 through actual expert operators and recurrent convolution to `ffn_out`. The preceding state/mix side has separately validated pieces: P1.221 captures and validates one mix output at graph/state slot 11; P1.222 validates that slot's normalized three-state stack; P1.223 validates later control arithmetic at slots 29/41 using captured `mixed_cur`; P1.224 bridges that control output to normalization; P1.225/P1.226 validate later RMS and learned norm-weight operations.

The captures do not yet join the later-pass mix computation to those control inputs. A deterministic byte comparison confirms the P1.221 slot-11 `mix_output` is not the same tensor as P1.223 `mixed_cur` at slots 29/41 (max absolute differences `9.73839` and `9.678871`). These are visit-specific values; reusing the slot-11 mix would be incorrect. The per-visit normalized state stack, learned query, probabilities and mix result are not captured for slots 29/41 in P1.221's trace.

## Next atomic work

P1.263 — extend the pinned upstream CPU capture to record the normalized state stack, query, scores/probabilities and mix output in the same run for visits 29/41, then validate the F32 score/softmax/weighted-state formula and bridge the resulting mix output bytewise to P1.223 `mixed_cur`. Do not connect the project FFN harness to slot-11 values by assumption.

## Evidence

- [P1.221 mix validation](2026-12-05-p1-221-ffn-mix-arithmetic.md), [capture](evidence/2026-12-05-p1-221-mix.tsv.gz) (SHA-256 `df28f51e6635ba0d9797b290fc5e043bdfef670e0e88b84c229e0a27ce46085f`)
- [P1.222 normalized stack](2026-12-05-p1-222-ffn-stack-validation.md)
- [P1.223 control validation](2026-12-05-p1-223-control-validation.md), [capture](evidence/2026-12-05-p1-223-control.tsv.gz) (SHA-256 `e41ab6a13b553ed23da3accb50d3dc45c34cce484784e8a4a8d40fcae1e9447a`)
- [P1.224 control-to-norm bridge](2026-12-05-p1-224-control-norm-bridge.md), [P1.225 RMS](2026-12-05-p1-225-ffn-rms-validation.md), and [P1.226 learned norm weight](2026-12-05-p1-226-ffn-norm-weight-validation.md)
- [P1.261 FFN branch harness](2026-12-06-p1-261-ffn-branch-harness.md)
