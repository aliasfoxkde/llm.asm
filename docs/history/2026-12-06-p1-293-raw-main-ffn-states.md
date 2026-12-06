# P1.293 — raw main FFN mix states

## Result

Extended the strict pinned capture with a separate main FFN raw-state sidecar. The graph ancestry is validated as the recursive `blocks` mix followed by `cur`; sidecar roles preserve the resulting state order: `blocks[-1]`, `blocks[-2]`, then `cur`. Each raw input is F32 `[2304,8,1,1]` at slots 29 and 41.

The baseline-safe C RMS operator at epsilon `1e-6` reconstructs the P1.263 normalized `[2304,3,8,1]` main FFN stack bytewise, all 55,296 values per slot. The capture target also compares the existing primary control, controller projection, loop-message and raw loop-message artifacts bytewise before succeeding.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-293-validation.json)
- [Raw main FFN sidecar](evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz)
- [Build and invocation](evidence/2026-12-06-p1-293-build.txt)
- [Quality checks](evidence/2026-12-06-p1-293-quality.txt)
- Reproduce with `make capture-inkling-ffn-mix-raw INKLING_MODEL=/path/to/model.gguf` followed by `make test-inkling-ffn-mix-raw INKLING_MODEL=/path/to/model.gguf`.

## Boundary and next work

The raw state tensors still originate from the pinned reference runtime. P1.294 will use the raw sidecar in the FFN branch to normalize each state and compute the residual mix, removing the normalized-stack capture from that branch. No full runtime, GPU, or performance result is claimed. T5500 at `192.168.0.203` remains unreachable.
