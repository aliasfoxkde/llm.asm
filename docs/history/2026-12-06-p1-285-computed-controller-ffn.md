# P1.285 computed controller into CPU FFN branch

## Result

Extended the established controller/RMS/learned-weight/FFN verifier with an optional pinned P1.281 controller-projection sidecar. In this mode, the harness:

1. Computes the layer-11 state mix using the catalog-bound query and the validated runtime AVX2/FMA state-mix path.
2. Combines that computed current vector with the captured loop message and runs baseline-safe C RMS normalization over the two 2,304-element rows per token. The resulting 4,608-value controller input matches the P1.281 capture bytewise.
3. Loads controller down/gain/forget tensors plus the FFN norm and state-mix query through the verified catalog reader in one full model identity pass.
4. Computes the down projection and gates with the tinyBLAS-matched AVX2/FMA matvec, runs `tanhf`, then feeds the computed gates into the checked C controller.
5. Passes the computed controller output through C RMS, catalog-bound FFN norm weighting, and the established C projection/aggregation/convolution branch.

Computed controller, RMS, and weighted values match the pinned references bytewise for slots 29 and 41 (18,432 values per stage per visit). The downstream FFN branch validates 192 routes, 55,296 normalized projection inputs, convolution history/state slices, and replay/reset gates. The existing first-pass slot 11 remains on its independently pinned input.

## Evidence

- [Machine-readable validation](evidence/2026-12-06-p1-285-validation.json)
- [Build and invocation](evidence/2026-12-06-p1-285-build.txt)
- [Quality checks](evidence/2026-12-06-p1-285-quality.txt)
- [Branch verifier](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- [P1.281 controller sidecar](evidence/2026-12-06-p1-281-controller-projection.tsv.gz)

## Boundary

The normalized state stack, loop message, later router choices/weights, and additional recurrent references remain capture-fed. This is not complete Inkling model inference, a GPU execution, or a performance benchmark. T5500 at `192.168.0.203` remains unreachable.
