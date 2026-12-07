# P1.371 — Corrected positioned layer-0 baseline

Regenerated the P1.365–P1.369 layer-0 capture chain after explicitly assigning token positions 0–7. Every raw trace records those IDs, and each T5500 capture used CPU0, one thread, `n_gpu_layers=0` and an empty `CUDA_VISIBLE_DEVICES`.

All acceptance checks pass on the corrected traces:

- P1.365: 21 graph roles, 48 fused-attention callbacks and finite selected values.
- P1.366: all 24,576 fused-attention outputs match the dense F64 oracle with maximum error `1.90735e-6` (limit `5e-4`).
- P1.367: gate input matches P1.174 bitwise; gate, sigmoid and flash checks pass; gated product maximum error is `7.15256e-7` (limit `2e-5`).
- P1.368: output projection input equals the gated product bitwise; Q6_K×Q8_K dense maximum error is `7.67269e-8` across 18,432 outputs (limit `0.005`).
- P1.369: initial history is zero; the convolution window ends with the projected activation bitwise; ordered F32 convolution, residual and scaled `attn_out` all match exactly across 18,432 outputs.

The former zero-position artifacts were not discarded. They are retained as `docs/history/evidence/2026-12-07-p1-36*-zero-position-superseded*` alongside the corrected canonical captures, validation JSON and T5500 manifests. The mismatch with P1.177 is now explained by unset batch positions; its same-position replay and corrected input agree within `3.82e-6`.

- Corrected validation JSONs: [P1.365](evidence/2026-12-07-p1-365-validation.json), [P1.366](evidence/2026-12-07-p1-366-validation.json), [P1.367](evidence/2026-12-07-p1-367-validation.json), [P1.368](evidence/2026-12-07-p1-368-validation.json), and [P1.369](evidence/2026-12-07-p1-369-validation.json).
- [Position audit](2026-12-07-p1-370-batch-position-audit.md)
- [Phase task checklist](../tasks/phase-1-cpu-dispatch-quantization.md)
- [Capture and validation Make targets](../../Makefile)

All five C++ captures compile on T5500 with GCC 13.3 and `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`. Ruff, Python compilation, documentation checks and diff whitespace checks pass. GPU1 remained at 0 MiB; GPU0 retained 14,855 MiB. No GPU work or performance benchmark was run.

**Scope:** the fixed eight-token prompt and initial cache state, with correct explicit positions. This is a CPU operator-chain correctness baseline, not full-model generation, assembly integration, GPU support or performance evidence.

**Next atomic work:** continue the layer-0 CPU path with the post-`attn_out` residual/FFN-input join using the corrected positional capture discipline, while separately retaining a P1.177 capture audit trail.
