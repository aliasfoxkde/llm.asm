# P1.240 — Model-backed merged gate/up SITU validation

## Scope

Capture the layer-11 expert gate/up projection, both graph split views, the Inkling2 SITU output and the downstream expert projection at recurring state slots 11, 29 and 41.

## Result

The pinned upstream CPU graph produced all five required F32 tensors at each of the three visits. Each visit contains 147,456 merged projection values, 73,728 gate values, 73,728 up values, 73,728 activation outputs and 147,456 down-projection outputs. Splitting each `[2304,8,8]` merged output into its `[1152,8,8]` gate/up views matches both callback views bitwise.

The model metadata sets `situ_beta=4.0` and `situ_linear_beta=25.0`. An independent staged F32 implementation of `beta*tanh(gate/beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)` matches every captured SITU output within `2e-6`. Maximum absolute errors for slots 11, 29 and 41 are `9.54e-7`, `1.91e-6` and `9.54e-7`. The callback verifies that SITU descends from both views and the down projection descends from the same SITU output.

## Evidence

- [Machine-readable validation](evidence/2026-12-06-p1-240-validation.json)
- [Compressed model capture](evidence/2026-12-06-p1-240-situ.tsv.gz)
- [Build, run and source record](evidence/2026-12-06-p1-240-build.txt)
- [Deterministic tests](evidence/2026-12-06-p1-240-tests.txt)
- [Quality checks](evidence/2026-12-06-p1-240-quality.txt)
- [Capture source](../../scripts/reference/inkling_ffn_situ_capture.cpp)
- [Verifier and tests](../../scripts/verify_inkling_ffn_situ_capture.py) · [test source](../../scripts/test_inkling_ffn_situ_capture.py)

## Boundary and next work

This validates the upstream CPU operator path for a fixed prompt. It does not implement the Inkling runtime, validate the quantized down projection independently, generate text, or establish quality/performance/GPU/hybrid support. Next: P1.241 — audit the model's expert down-projection formats against existing row/operator coverage and choose a bounded arithmetic validation.
