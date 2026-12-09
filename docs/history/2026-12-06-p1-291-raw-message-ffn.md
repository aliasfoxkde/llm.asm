# P1.291 — raw loop-message states through the CPU FFN branch

## Result

Extended the computed controller/FFN verifier to accept the P1.290 raw bank and `bank_out` sidecar directly. This run does not load P1.287's normalized loop-message stack. It computes baseline-safe RMS normalization at epsilon `1e-6`, then calls the pairwise state-mix operator with the catalog-bound layer-11 query 3. The computed message is checked against the P1.263 captured message oracle before it enters the controller.

At slots 29 and 41, the raw-derived message, controller output, controller RMS, learned norm weighting, and normalized FFN bridge match bytewise. The full existing 55,296-value input bridge and route/projection/aggregation, convolution, state and replay gates pass. The default P1.285/P1.288 verifier paths remain opt-in and unchanged.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-291-validation.json)
- [Build and invocation](evidence/2026-12-06-p1-291-build.txt)
- [Quality checks](evidence/2026-12-06-p1-291-quality.txt)
- [Branch verifier](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- Reproduce with `make test-inkling-controller-loop-message-raw INKLING_MODEL=/path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`.

## Boundary and next work

The two raw source tensors still come from the pinned reference capture; later route and recurrent values remain captured as well. This is a connected CPU path, not full Inkling inference, GPU execution, or a performance result. T5500 at `192.168.0.203` remains unreachable. Next, audit remaining captured states for P1.292.
