# P1.338 — Layer-0 V projection capture

## Result

Captured the exact V path on T5500 with the pinned upstream CPU build, one thread and CUDA hidden. On this initial layer-0 SWA prompt, the V input aliases the Q input after `blk.0.attn_norm.weight`; the capture verifier confirms node identity and bitwise equality against P1.332. It records the raw `blk.0.attn_v.weight` Q5_K matrix result before convolution and the downstream `Vcur-0` callback after reshape and RMSNorm.

The captured F32 shapes are input `[2304,8]`, raw projection `[1024,8]`, and post-convolution callback `[128,8,8]`. All 34,816 captured values are finite. Model, source, capture program, binary and fixture hashes are pinned.

## Evidence

- [Capture validation](evidence/2026-12-07-p1-338-validation.json)
- [Artifact hash manifest](evidence/2026-12-07-p1-338-artifact-hashes.json)
- [T5500 model/GPU state](evidence/2026-12-07-p1-338-t5500-state.json)
- [Compressed capture](evidence/2026-12-07-p1-338-layer0-v-projection.tsv.gz)
- [Capture source](../../scripts/reference/inkling_layer0_v_projection_capture.cpp)
- [Capture verifier](../../scripts/verify_inkling_layer0_v_projection_capture.py)
- The remote strict warning-as-error build and pinned CPU capture passed. GPU0 remained the existing workload at 14,855 MiB / 0%; GPU1 remained idle at 0 MiB / 0%.

## Boundary

This is a CPU reference capture. P1.339 subsequently validates Q5_K operator parity; no graph scheduler, full runtime, GPU or performance claim is made.
