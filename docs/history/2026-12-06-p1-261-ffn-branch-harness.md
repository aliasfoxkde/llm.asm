# P1.261 — Deterministic FFN branch host harness

## Result

Added one reproducible command that validates the captured normalized FFN input bridge (P1.226→P1.244), then runs the C expert branch through actual IQ3_XXS gate/up weights, SITU, actual IQ4_NL down weights, selected router weighting, top-k ordered aggregation and role/visit-bound recurrent convolution. It closes at the pinned `ffn_out` capture for layer-11 visits 11/29/41.

All 55,296 normalized input values match bitwise. All 192 expert routes pass the established projection and aggregation checks. The convolution output matches the independent scalar reference within `2.8404e-6` (`1e-4` limit) and captured `ffn_out` within `5.2744e-4` (`0.005` limit). State isolation, recurrent tails, chunk parity and reset replay pass.

## Evidence

- [Harness validation JSON](evidence/2026-12-06-p1-261-validation.json)
- [Harness](../../scripts/verify_inkling_ffn_branch_harness.py)
- [Integrated operator-chain verifier](../../scripts/verify_inkling_down_aggregate_convolution.py)
- [P1.226 normalized inputs](evidence/2026-12-05-p1-226-norm-weight.tsv.gz) and [P1.244 direct gate/up inputs](evidence/2026-12-06-p1-244-gate-up-input.tsv.gz)

## Boundary

This host harness integrates the CPU FFN expert branch only. The attention projection/residual and loop-state/mix path remain separately validated; there is no complete physical-layer graph, GGUF runtime loader, generation, performance, GPU or hybrid claim. P1.262 confirms a missing later-pass mix capture; P1.263 will fill that reference gap before attention/state-to-FFN joining.
