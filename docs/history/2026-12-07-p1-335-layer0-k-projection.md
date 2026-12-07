# P1.335 — Layer-0 K projection capture

## Result

Captured the exact layer-0 K path on the T5500 with the pinned upstream CPU build, one thread and CUDA hidden. The first capture attempt exposed an incorrect full-attention assumption: layer 0 is SWA, and on the initial prompt graph K aliases the shared Q input after `blk.0.attn_norm.weight`. The corrected capture records that normalized input, the raw `blk.0.attn_k.weight` Q5_K matrix output before convolution, and the later `Kcur-0` callback.

The F32 shapes are input `[2304,8]`, raw projection `[1024,8]`, and post-convolution callback `[128,8,8]`. All 34,816 captured values are finite. The model, source, capture program, binary, raw trace and compressed fixture hashes are pinned.

## Evidence

- [Capture validation](evidence/2026-12-07-p1-335-validation.json)
- [Artifact hash manifest](evidence/2026-12-07-p1-335-artifact-hashes.json)
- [T5500 model/GPU state](evidence/2026-12-07-p1-335-t5500-state.json)
- [Compressed capture](evidence/2026-12-07-p1-335-layer0-k-projection.tsv.gz)
- [Capture source](../../scripts/reference/inkling_layer0_k_projection_capture.cpp)
- [Capture verifier](../../scripts/verify_inkling_layer0_k_projection_capture.py)
- The remote `g++ -O2 -std=c++17 -Wall -Wextra -Werror` build and pinned CPU capture passed. GPU0 remained at the pre-existing user workload (14,855 MiB, 0%); GPU1 remained idle (0 MiB, 0%).

## Boundary

This captures CPU reference tensors only. It does not validate Q5_K operator parity, graph dispatch, full inference, GPU execution or performance.

P1.336 subsequently composed the baseline assembly Q8_K packer and Q5_K row API against all eight captured inputs and outputs; see the [P1.336 report](2026-12-07-p1-336-layer0-k-projection-runtime.md).
