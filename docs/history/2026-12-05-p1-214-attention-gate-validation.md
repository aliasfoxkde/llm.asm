# P1.214 — Layer-11 attention gate and composition validation

## Result

Captured the fused attention output, layer-11 Q6_K gate projection, sigmoid output, and gated attention in one CPU-only upstream context for loop visits at state slots 11, 29, and 41. Validated the capture against prior Q6_K projection evidence and independent F64 sigmoid/dense attention references.

| Slot | Gate projection vs P1.177 | Sigmoid max error | Flash vs P1.212 dense ref | Gated multiply max error |
|---:|---:|---:|---:|---:|
| 11 | 0 | 5.96e-8 | 1.91e-6 | 2.09e-7 |
| 29 | 0 | 5.96e-8 | 1.43e-6 | 1.19e-7 |
| 41 | 0 | 5.96e-8 | 1.91e-6 | 1.79e-7 |

All comparisons pass the configured `2e-5` absolute tolerance. The attention tensor from this new capture is also checked against the independent dense reference before the multiplication comparison. All 3,072 gated output values per visit are validated.

## Provenance and validation

- Pinned upstream source revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Fixed prompt: `What is 1 + 1?` (8 tokens); CPU-only, `n_gpu_layers=0`, one thread.
- Capture host: `SWARMONE`, Debian 13, AMD Ryzen 7 5700U (8 cores/16 threads); neither target system.
- Capture source: `scripts/reference/inkling_attn_gate_capture.cpp`; validator: `scripts/verify_inkling_attn_gate.py`.
- Validator command is recorded in [build and run provenance](evidence/2026-12-05-p1-214-build.txt).
- Evidence: [validation JSON](evidence/2026-12-05-p1-214-validation.json), [compressed raw tensors](evidence/2026-12-05-p1-214-attn-gate.tsv.gz), [runtime log](evidence/2026-12-05-p1-214-capture.log.gz), [validator output](evidence/2026-12-05-p1-214-validation.txt).

## Boundary

This validates the gate projection's existing Q6_K path, sigmoid and multiply after fused attention for three visits. The output projection `blk.11.attn_output.weight`, recurrent convolution composition, complete `llm.asm` Inkling inference, generation, adapter behavior, semantic quality, target performance, GPU execution and hybrid scheduling are not validated.

## Next tasks

- P1.215 — capture `blk.11.attn_output.weight` input/output for slots 11/29/41 and validate Q8_0 projection arithmetic independently.
- P1.216 — validate the attention-output recurrent convolution using its pinned filter and the existing state-slice/visit harness.
