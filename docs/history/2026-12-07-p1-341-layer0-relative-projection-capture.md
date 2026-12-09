# P1.341 — Layer-0 relative-position projection capture

Captured the pinned one-thread CPU reference boundary on T5500 using its host-native `GGML_NATIVE=ON` upstream build. The trace contains the normalized F32 `[2304,8]` input, raw BF16-weight `MUL_MAT` F32 `[384,8]` output, and post-clip `Rcur-0` F32 `[16,24,8]` callback. The capture verifier confirms exact roles, source weight identity, dimensions, prompt, upstream revision, and 24,576 finite values.

- [Validation JSON](evidence/2026-12-07-p1-341-validation.json)
- [T5500 and GPU state](evidence/2026-12-07-p1-341-t5500-state.json)
- [Compressed capture](evidence/2026-12-07-p1-341-layer0-relative-projection.tsv.gz)
- [Capture source](../../scripts/reference/inkling_layer0_relative_projection_capture.cpp)
- [Capture verifier](../../scripts/verify_inkling_layer0_relative_projection_capture.py)

The first workstation-native binary faulted with SIGILL on T5500 and was discarded. A follow-up candidate initially omitted the `Rcur` tensor due to an incorrect callback shape predicate; after correcting the predicate, the host-native run and all capture checks passed. The accepted binary was compiled on T5500 against the pinned source/build. GPU0 remained at its pre-existing user workload; GPU1 stayed idle.

**Boundary:** CPU capture and structure/value validation only. P1.342 will compare raw outputs to the independent BF16 projection equation and validate clipping. No assembly parity, full runtime, GPU execution or performance claim.
