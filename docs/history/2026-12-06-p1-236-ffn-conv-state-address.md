# P1.236 FFN recurrent history and state-write address map

## Scope

Derive the layer-11 FFN convolution history read and recurrent state write byte ranges for core visit slots 11, 29 and 41.

## Result

Pinned metadata/source geometry uses a short-convolution cache length of four, three F32 history values per channel, and 6,656 recurrent channels. Each state row therefore contains 19,968 elements or 79,872 bytes. P1.195 binds the FFN role to channels `[4352, 6656)`, a 2,304-channel slice.

`graph::convolve` makes the history view at `offset * history->nb[1]`; after the history reshape, this equals `4352 * 3 * 4 = 52,224` bytes in each recurrent row. `build_conv_state_store` targets the same offset using `offset * (n_conv - 1) * ggml_element_size(state)`. Its static-convolution path selects the final three history columns from the concatenated input. The range length is `2304 * 3 * 4 = 27,648` bytes. P1.203 model-backed state-owner evidence confirms pass/slot bindings 0/11, 1/29, 2/41 and FFN slice isolation for each visit.

The per-sequence state write starts at byte offsets 930,816, 2,368,512 and 3,326,976 for slots 11, 29 and 41, respectively. The derived ranges stay within the 3,833,856-byte 48-slot recurrent allocation.

## Evidence

- [Address map JSON](evidence/2026-12-06-p1-236-state-address.json)
- [Source and prior-state evidence record](evidence/2026-12-06-p1-236-source.txt)
- [Verifier](../../scripts/verify_inkling_ffn_conv_state_address.py)
- [Deterministic tests](../../scripts/test_inkling_ffn_conv_state_address.py)
- [Prior shared-state validation](evidence/2026-12-05-p1-203-cross-pass-state-validation.json)

## Boundary and next work

This map combines pinned source formulas with validated metadata and prior scalar state-owner evidence. It does not directly capture the upstream graph `CPY` node or establish `llm.asm` stateful inference. Next: P1.237 — capture the top-k expert aggregation result and validate its ordered F32 reduction as the convolution input.
