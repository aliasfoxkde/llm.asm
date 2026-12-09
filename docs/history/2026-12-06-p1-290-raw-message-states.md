# P1.290 — captured raw loop-message states

## Result

The reference capture now has an optional raw-message sidecar. For each captured visit it records the two source tensors feeding the normalized message stack: the sole prior-pass bank block output and `bank_out`, the previous pass's terminal core output. Both are F32 `[2304,8,1,1]` tensors. P1.263 control output, P1.281 controller projection, and P1.287 normalized message sidecar were compared bytewise against their pinned artifacts and did not change.

The verifier checks the model and sidecar hashes, source revision, query lineage, role names, shapes, and finite values. Baseline-safe C RMSNorm at epsilon `1e-6` reconstructs all 36,864 normalized values bytewise at both slots 29 and 41.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-290-validation.json)
- [Raw state sidecar](evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz)
- [Build and invocation](evidence/2026-12-06-p1-290-build.txt)
- [Quality checks](evidence/2026-12-06-p1-290-quality.txt)
- Reproduce with `make capture-inkling-loop-message-raw INKLING_MODEL=/path/to/model.gguf` followed by `make test-inkling-loop-message-raw INKLING_MODEL=/path/to/model.gguf`.

## Boundary and next work

The raw bank and `bank_out` values remain captures from the upstream graph. P1.291 should normalize these raw captures in the controller/FFN branch and compute the message without reading P1.287's already-normalized stack. This is CPU connector validation, not full model inference, a GPU result, or a performance benchmark. T5500 at `192.168.0.203` remains unreachable.
