# P1.311 — Compute the prompt-token embedding state

## Result

Added `inkling_bf16_gather_rows`, a checked SysV x86-64 assembly routine that gathers requested rows from a GGML `[row_width, vocabulary]` BF16 tensor. Its SIMD body uses SSE2 unpack/shift operations to widen eight BF16 values per iteration by exact high-word placement; a scalar tail handles arbitrary widths. It validates dimensions, arithmetic and pointer-range overflow, and all IDs before writing output. The API requires valid readable input spans disjoint from the output span.

The verifier memory maps the pinned 11,425,259,648-byte IQ3_S GGUF and reads only the selected embedding pages and 9,216-byte token norm vector after authenticating the entire model hash. It gathers tokenizer IDs `[1775, 149884, 220, 16, 196986, 220, 16, 30]`, converts 18,432 BF16 values, applies pinned-epsilon RMSNorm and learned F32 token weighting, then compares with the raw initial FFN block state.

## Validation

- `make test-inkling-bf16-gather`: 3 deterministic tests pass for widths 1, 7, 8, 9 and 2,304; exact special BF16 encodings; invalid ID atomicity; invalid dimensions and overflow.
- `make verify-inkling-token-embedding INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`: passes; all 18,432 values match captured `block_previous_raw_state` bitwise at recurrent visits 29/41.
- The full model SHA-256 was verified both from the local model path and directly on T5500. Assembly and baseline C libraries pass the no-VEX/AVX audit. Ruff, Python byte-compilation, documentation checks and `git diff --check` pass.

Machine-readable details are in [the validation manifest](evidence/2026-12-06-p1-311-validation.json).

## Scope boundary

This is an independently verified low-level operator and a connected source-derived state calculation. It has not yet replaced the captured initial block state in the downstream controller/FFN mix. The layer-5 state and attention/residual inputs remain capture-fed. This is not full Inkling runtime, a GPU result, or a performance benchmark.

## Next task

P1.312: feed the computed initial state into the FFN mix stack and require the existing downstream controller, router, expert projection, aggregation, convolution and replay checks to pass.
