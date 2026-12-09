# P1.367 — Layer-0 gate and gated-attention validation

The corrected capture explicitly sets token positions 0–7; the zero-position predecessor is preserved as [superseded evidence](evidence/2026-12-07-p1-367-layer0-attn-gate-zero-position-superseded.tsv.gz). Captured the layer-0 Q5_K gate input and preactivation, sigmoid, fused attention and gated product from one fixed-prompt CPU run. The final-token gate input matches the accepted P1.174 activation bitwise (SHA-256 `d4ea6aa9348b27dc47aa11a276e2f3bdcdebf2a70c18dac5921c15f9563ef924`). The gate projection matches the prior accepted Q5_K projection within `1.430511e-6`; the sigmoid matches an independent F64 formula within `5.960464e-8`.

The same-run flash output matches the P1.366 dense F64 reference within `1.907349e-6`. Multiplying that dense reference by the independently reconstructed sigmoid matches the captured gated product across 24,576 values with max error `7.152557e-7` (limit `2e-5`).

- [Validation JSON](evidence/2026-12-07-p1-367-validation.json)
- [T5500 hardware/tool/model state](evidence/2026-12-07-p1-367-t5500-state.json)
- [Compressed same-run gate capture](evidence/2026-12-07-p1-367-layer0-attn-gate.tsv.gz)
- [Capture source](../../scripts/reference/inkling_layer0_attn_gate_capture.cpp)
- [Validator](../../scripts/verify_inkling_layer0_attn_gate.py)
- [P1.174 Q5_K gate projection evidence](2026-12-05-p1-174-all-q5-projections.md)
- [P1.366 dense attention validation](2026-12-07-p1-366-layer0-flash-attention.md)

The tracer compiled on T5500 with GCC 13.3 and `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`. It used CPU 0, one thread, `n_gpu_layers=0`, and an empty `CUDA_VISIBLE_DEVICES`. GPU1 remained at 0 MiB after the run while GPU0 retained 14,855 MiB. No GPU work or performance benchmark was run.

**Boundary:** layer-0 gate and fused gated-attention arithmetic only. The Q5_K layer-0 gate input/preactivation are cross-checked against the prior P1.174 capture; the attention input is cross-checked against P1.366. Output projection and post-convolution `attn_out` remain unvalidated. **Next atomic work:** P1.368 — capture the layer-0 Q6_K attention output projection input/output and compare the input to this gated product and the output to an independent Q6_K×Q8_K reference.
