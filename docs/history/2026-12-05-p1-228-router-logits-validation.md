# P1.228 MoE router logits validation

## Scope

Captured the layer-11 router matrix, normalized activation and all router logits at state slots 11, 29 and 41, then compared the outputs with independent F64 dense dot products.

## Method and result

- Capture source: `scripts/reference/inkling_ffn_router_capture.cpp`; verifier: `scripts/verify_inkling_ffn_router_capture.py`.
- Upstream revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA-256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Router weight `blk.11.ffn_gate_inp.weight`: F32 `[2304,128]`; activation: F32 `[2304,8]`; logits: F32 `[128,8]`.
- The 1,024 logits per slot match `activation[8,2304] @ weight[128,2304].T` within `1.597e-6` maximum absolute error. Acceptance tolerance is `1e-5`.
- The captured activation pointer is the learned FFN norm-weight MUL output in the same run and its node label matches P1.227.

## Boundary and next work

This validates only the router projection. Gate probabilities, expert selection, expert FFN, full generation, quality, performance, GPU and hybrid scheduling remain unvalidated. Next: P1.229 — capture router gate probabilities and validate the configured gating function at slots 11/29/41.
