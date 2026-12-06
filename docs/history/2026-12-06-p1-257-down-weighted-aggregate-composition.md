# P1.257 — Compose C down projection and weighted aggregation

## Result

Composed the model-backed C IQ3_XXS gate/up projection, scalar C SITU, actual-tensor IQ4_NL down dispatcher and C weighted MoE aggregation across 192 routes at layer-11 state slots 11, 29 and 41. Router weights and selected IDs come from the pinned P1.237/P1.231 captures, and their token/top-k position order is checked against P1.254 inputs.

All 55,296 aggregated output values pass against the upstream aggregate and matching recurrent convolution inputs with a `0.005` tolerance. Maximum absolute error is `3.8267e-4` at slot 11; RMS is `3.5203e-5`. Slot 29 maximum is `9.54e-7`; slot 41 maximum is `3.6836e-5`. The underlying IQ3/SITU/down projection also passes its P1.254 limits. The aggregation library's no-AVX audit passes.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-257-validation.json)
- [Build/source record](evidence/2026-12-06-p1-257-build.txt)
- [Quality log](evidence/2026-12-06-p1-257-quality.txt)
- [Integrated verifier](../../scripts/verify_inkling_c_down_weighted_aggregate.py)
- [Down-chain verifier](../../scripts/verify_inkling_iq3_situ_iq4_down_composition.py)

## Boundary

This validates the full down-projection and weighted aggregation edge against the captured recurrent convolution input. The C recurrent convolution has not yet consumed this newly composed tensor; P1.258 will pass it through the checked C convolution API and compare with an independent scalar reference. No graph runtime, generation or performance claim.
