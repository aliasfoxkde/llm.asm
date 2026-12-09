# P1.272 remaining capture-fed FFN input audit

## Current connected branch inputs

P1.269 computes C loop control/RMS/norm-weight values for later visits, sends computed normalized arrays into C IQ3_XXS projection, and runs SITU, IQ4_NL down projection, aggregation and recurrent convolution. The new verified catalog binding supplies actual gate/up/down model payloads.

Remaining captured inputs include: later-pass `mixed_cur`, forget/gain gates and message; P1.226 learned norm-weight vector; selected expert IDs and applied weights; SITU/downstream comparison tensors; recurrent convolution history/state and captured `ffn_out`. The attention side and cross-layer loop schedule are outside this branch.

## Smallest next tensor binding

The pinned 704-record catalog describes `blk.11.ffn_norm.weight` as F32, rank 1, shape `(2304,)`, raw type 0, byte size 9,216. It is read directly into P1.226 captures as the learned normalization vector and is a simple replacement for one remaining capture-fed model parameter. The C controller's matrix weights, message path, router selection/normalization, convolution kernels, and state transition require their own operator/input integration; they should not be bundled into this small task.

## Evidence and boundary

- [Machine-readable layer-11 tensor map](evidence/2026-12-06-p1-272-tensor-map.json)
- [Quality checks](evidence/2026-12-06-p1-272-quality.txt)
- [P1.269 connected C branch](2026-12-06-p1-269-control-norm-ffn-composition.md)
- [P1.271 verified expert-weight binding](2026-12-06-p1-271-catalog-bound-expert-weights.md)
- [P1.198 visit-bound convolution](2026-12-05-p1-198-visit-bound-convolution-dispatch.md)
- [P1.203 cross-pass state](2026-12-05-p1-203-cross-pass-convolution-state.md)

This is a capture-input audit, not a model runtime. P1.273 binds the F32 FFN norm vector only.
