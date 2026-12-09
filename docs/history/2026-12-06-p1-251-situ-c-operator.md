# P1.251 — Implement and validate scalar C SITU

## Result

Added `inkling_situ_activate`, a baseline-safe scalar C implementation of the pinned Inkling2 SITU equation. It processes contiguous merged gate/up vectors by splitting each vector into 1152 gate and 1152 up values, then applies `beta*tanh(gate/beta)*sigmoid(gate)` and `linear_beta*tanh(up/linear_beta)` using source metadata beta values 4.0 and 25.0.

The C output matches all 221,184 captured SITU values across visits 11/29/41. Maximum absolute error is `1.9073486328125e-6`, below the fixed `2e-6` tolerance; per-visit RMS errors are about `1e-8`. Input merged projections bridge to P1.240 bitwise. Three deterministic tests cover multi-vector formula parity, the source-defined `linear_beta=0` branch, and fail-closed invalid parameters/non-finite input.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-251-validation.json)
- [Strict build and source record](evidence/2026-12-06-p1-251-build.txt)
- [Quality/test log](evidence/2026-12-06-p1-251-quality.txt)
- [C API](../../shared/inkling_situ.h) and [implementation](../../shared/inkling_situ.c)
- [Deterministic tests](../../scripts/test_inkling_situ.py)
- [Model-capture verifier](../../scripts/verify_inkling_situ_c_capture.py)
- [Pinned source-ordered capture](2026-12-06-p1-240-situ-validation.md)

## Boundary and next work

This is a standalone CPU operator validated against upstream captures; it is not an Inkling graph or production loader integration. Next: P1.252 — compose the P1.248 indexed projection API directly into this SITU API for all 192 captured routes and compare the C pipeline with P1.240 SITU outputs.
