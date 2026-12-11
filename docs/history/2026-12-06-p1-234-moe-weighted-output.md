# P1.234 post-expert router weighting validation

## Scope

Validate the source-defined multiplication of each selected expert's down-projection output by normalized router weights for layer-11 visits at recurrent state slots 11, 29 and 41.

## Result

Pinned upstream source sets `weight_before_ffn` only for Llama 4. Inkling2 therefore applies router weighting after expert FFN execution; the graph callback `ffn_moe_weighted` follows the expert down projection (and any optional down bias or post-expert normalization). The Inkling2 builder supplies `expert_weights_scale=8.0` and enables weight normalization with epsilon `1e-20`.

The CPU reference capture contains eight prompt tokens, eight selected experts per token and 2,304 output channels. At each visit, all 147,456 weighted output values match F32 multiplication bitwise. Applied weights also match normalized weights multiplied by eight bitwise, and the normalized inputs bridge to P1.233 bitwise.

## Capture correction

The first callback probe stopped graph execution after observing normalized weights because it failed to acknowledge the requested node in the scheduler callback. The corrected callback returns true after snapshotting. The weighted output can reuse the expert output buffer, so the corrected probe snapshots `ffn_moe_down-{slot}` before the weighted node executes. These capture semantics are encoded in the committed probe and exercised by the verifier contract.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-234-validation.json)
- [Compressed raw callback capture](evidence/2026-12-06-p1-234-weighted.tsv.gz)
- [Pinned source/build/run record](evidence/2026-12-06-p1-234-build.txt)
- [Capture source](../../scripts/reference/inkling_ffn_moe_weighted_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_moe_weighted_capture.py)
- [Deterministic verifier tests](../../scripts/test_inkling_ffn_moe_weighted_capture.py)

## Boundary and next work

This validates only upstream CPU reference graph arithmetic at the captured prompt/visits. It does not validate the expert projection kernel independently, post-convolution/state updates, `llm.asm` inference, generation, quality, performance, GPU, or hybrid execution. Next atomic task: P1.235 — map the weighted expert output into the FFN post-convolution boundary and state update.
