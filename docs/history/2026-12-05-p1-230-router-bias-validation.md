# P1.230 MoE router selection-bias validation

## Scope

Captured sigmoid probabilities, the learned expert-selection bias and biased scores at layer-11 state slots 11, 29 and 41. The verifier checks the bias broadcast add against captured P1.229 probabilities.

## Result

- Bias tensor: `blk.11.exp_probs_b.bias`, F32 `[128]`.
- Probability and biased-score tensors: F32 `[128,8,1,1]`.
- At every visit, all 1,024 outputs equal `probability + bias` using explicit F32 arithmetic bitwise (maximum error 0).
- The GGUF names the materialized view with a `.bias` suffix; the build record captures the inspected graph name and tensor contract.

## Boundary and next work

This validates selection-bias addition only. Top-k expert selection, expert weights, expert FFN, full inference, quality, performance, GPU and hybrid remain unvalidated. Next: P1.231 — map and capture top-k expert selection from the biased scores at slots 11/29/41.
