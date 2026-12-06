# P1.283 computed controller gates

## Result

The pinned capture provides normalized controller inputs at recurrent slots 29 and 41. This check binds `loop_ffn_ctrl_down`, `loop_ffn_ctrl_gain`, and `loop_ffn_ctrl_forget` from the verified GGUF catalog in one full-file identity pass. Baseline-safe scalar F32 matvec computes the 64-value down projection, both 2,304-value gate projections for eight tokens, and `tanhf` produces the gates.

Computed gates are compared with P1.263 captured values. All values are finite and errors remain below the fixed `6e-6` absolute threshold:

| Slot | Gain max abs error | Forget max abs error |
|---:|---:|---:|
| 29 | 5.8413e-6 | 4.7088e-6 |
| 41 | 4.6939e-6 | 3.3416e-6 |

The results are bounded, not bytewise equal. The down/gain/forget weights are catalog-bound and their payload SHA256 values are included in the JSON evidence.

## Evidence

- [Machine-readable validation](evidence/2026-12-06-p1-283-validation.json)
- [Quality checks](evidence/2026-12-06-p1-283-quality.txt)
- [Gate test](../../scripts/test_inkling_controller_gates.py)
- [Catalog payload loader](../../scripts/verify_inkling_control_projection_capture.py)
- Reproduce with `make test-inkling-controller-gates INKLING_MODEL=<local GGUF path>`.

## Boundary

This validates computed gates, not the final C controller output. Controller current/message values, state mixing, and later recurrent references remain capture-fed. No full model inference, GPU run, or performance benchmark is claimed. T5500 at `192.168.0.203` remains unreachable.
