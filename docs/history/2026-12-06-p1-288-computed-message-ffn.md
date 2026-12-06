# P1.288 — computed loop message through the CPU FFN branch

## Result

Extended the existing controller/FFN branch verifier with an optional P1.287 loop-message sidecar. The verifier checks its pinned hash and source metadata, validates the message stack shape and query ancestry, binds `blk.11.loop_msg_query.weight` through the model catalog, and computes query 3 using `inkling_state_mix_apply_pairwise`.

At slots 29 and 41, the computed message matches the captured message bytewise. Feeding it into the existing CPU controller branch preserves exact controller output, controller RMS, learned norm weighting, and the normalized 55,296-value FFN bridge. The existing route, projection, aggregation, convolution, state and replay gates all pass. Without `--loop-message-trace`, the prior P1.285 path is unchanged.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-288-validation.json)
- [Build and invocation](evidence/2026-12-06-p1-288-build.txt)
- [Quality checks](evidence/2026-12-06-p1-288-quality.txt)
- [Branch verifier](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- Reproduce with `make test-inkling-controller-loop-message INKLING_MODEL=/path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`.

## Boundary and next work

The branch still uses captured normalized state stacks and downstream route/recurrent references. This is a connected CPU path, not full Inkling inference, a GPU result, or a throughput benchmark. The T5500 at `192.168.0.203` remains unreachable (`No route to host`). Next, audit the remaining source-backed controller/FFN inputs and choose the smallest connector for P1.289.
