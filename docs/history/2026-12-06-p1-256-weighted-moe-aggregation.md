# P1.256 — Weighted MoE aggregation

## Result

Added a baseline-safe C API to apply the captured scaled router weights and reduce selected expert outputs in top-k selection-position order. The API validates dimensions, expert IDs and finite inputs before writing output; inactive `-1` routes are skipped and an all-inactive token reduces to zeros. F32 multiply/add order is preserved, with contraction disabled in supported builds.

A deterministic four-test suite covers nonnumeric expert-ID ordering, inactive/empty selections, invalid IDs, nonfinite values and output preservation on failure. The model-backed verifier consumes P1.237 expert outputs and applied weights plus P1.231 selected IDs for all 8 tokens at layer-11 visits 11/29/41. All 192 routes and 55,296 aggregate outputs match P1.237 and the corresponding P1.202 recurrent convolution inputs bitwise. The compiled library passes the baseline no-AVX audit.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-256-validation.json)
- [Build/source record](evidence/2026-12-06-p1-256-build.txt)
- [Quality log](evidence/2026-12-06-p1-256-quality.txt)
- [C API](../../shared/inkling_moe_aggregate.h) and [implementation](../../shared/inkling_moe_aggregate.c)
- [Synthetic tests](../../scripts/test_inkling_moe_aggregate.py)
- [Model capture verifier](../../scripts/verify_inkling_moe_aggregate_c_capture.py)

## Boundary

The C API has been validated on captured upstream expert outputs and weights; it has not yet been fed the P1.254 C IQ4_NL outputs in a single composed run. It is not bound to the GGUF runtime/graph schedule and provides no generation or performance claim. Next: P1.257 composes C down projection, weighted aggregation and recurrent convolution.
