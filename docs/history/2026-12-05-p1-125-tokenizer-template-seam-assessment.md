# P1.125 tokenizer/template seam assessment

- **Date:** 2026-12-05
- **Status:** complete as a source-backed design assessment; no runtime change is justified yet.
- **Finding:** the HTTP server already has explicit `qwen3`, `chatml`, and `llama3` template selection (`scripts/server.py`, `--chat-template`). The native inference CLI instead documents a Qwen3 template and `--raw` bypass (`01-qwen3-inference/main.asm`, `shared/tokenizer.asm`). Model loading obtains vocabulary and tokenizer data from the `.asmbin` container; there is no architecture-selectable GGUF tokenizer/template loading path.
- **Decision:** do not add an `inkling2_loop` CLI/template selector. A selector alone would imply support while leaving Inkling vocabulary encoding, special-token mapping, recurrent graph execution, and adapter application unsupported. Keep the existing Qwen3/default and `--raw` paths unchanged. A future seam should be introduced with a real architecture-specific converter/runtime contract and fixture parity, not as a label-only option.
- **Validation:** source inspection only; P1.124's pinned tokenizer/template fixture remains the external tokenizer oracle. No inference behavior changed.
- **Evidence:** [native CLI template flags](../../01-qwen3-inference/main.asm), [native Qwen3 template implementation](../../shared/tokenizer.asm), [server template selector](../../scripts/server.py), [P1.124 tokenizer fixture](2026-12-05-p1-124-inkling-tokenizer-fixture.md), [runtime gap contract](../research/2026-12-04-inkling2loop-runtime-gap.md).

## Next

P1.127 — define and validate the smallest architecture-specific tokenizer/conversion boundary against the pinned Inkling fixture before any recurrent graph or adapter implementation.
