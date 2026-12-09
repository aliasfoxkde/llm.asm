# P1.226 learned FFN norm-weight validation

## Scope

Validated the learned layer-11 FFN norm-weight multiply after the RMS operation at state slots 11, 29 and 41 using the pinned upstream CPU reference.

## Method and result

- Capture source: `scripts/reference/inkling_ffn_norm_weight_capture.cpp`; verifier: `scripts/verify_inkling_ffn_norm_weight_capture.py`.
- Upstream revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- The direct consumer of each selected RMS output is an F32 MUL by `blk.11.ffn_norm.weight`, a 2,304-element F32 vector. The 18,432 outputs per slot match explicit F32 elementwise multiplication against P1.225 RMS captures bitwise.
- The callback returns true for each selected normalization node so the upstream graph scheduler continues to the consumer callback; this behavior is documented in the build record.

## Boundary and next work

This validates the learned normalization weight multiply only. It does not validate the MoE router, expert selection, FFN expert projections, full generation, quality, performance, GPU, or hybrid scheduling. Next: P1.227 — audit the normalized FFN activation path into the MoE router at the same three state slots.
