# P1.269 C control/normalization to FFN composition

## Result

Added `verify_inkling_control_norm_ffn_branch.py` and optional computed activation overrides through the existing validated projection/convolution chain. For layer-11 state slots 29/41, actual P1.263 `mixed_cur`, gates and message flow through the C controller, C RMS normalization, and C learned norm-weight multiply. Each intermediate matches its corresponding pinned upstream capture bytewise. The resulting normalized arrays are supplied directly to the C IQ3_XXS projection path; before projection, the verifier requires exact equality with the captured gate/up activation inputs.

The complete branch validates 55,296 normalized inputs, 192 selected routes, IQ3_XXS/SITU/IQ4_NL, weighted aggregation and recurrent convolution. The maximum independent scalar convolution error is `2.8404e-6` (<`1e-4`); captured `ffn_out` errors are `5.2744e-4`, `3.8147e-6`, and `7.8201e-5` at slots 11/29/41 (<`0.005`). State isolation, history, chunk parity and reset replay gates pass. The C controller/RMS library and nested aggregation code pass no-AVX audits.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-269-validation.json)
- [Build/run provenance](evidence/2026-12-06-p1-269-build.txt)
- [Quality checks](evidence/2026-12-06-p1-269-quality.txt)
- [Composed harness](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- [Projection override seam](../../scripts/verify_inkling_iq3_situ_iq4_down_composition.py)

## Scope boundary

The later-pass controller operands and several downstream references remain pinned captures; slot 11 uses its separately captured normalized activation. This is a connected CPU operator branch, not a model loader, executable full physical layer, generation runtime, GPU path or performance benchmark. P1.270 audits payload ownership and recurrent scheduling prerequisites for a minimal layer connector.
