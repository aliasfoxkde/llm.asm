# P1.27 — Q8_0 decoder parity with compiled C oracle

- **Date:** 2026-12-04
- **Task ID:** P1.27
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Independently compare the Python Q8_0 decoder with a compiled C fixture implementing the pinned upstream block layout and dequantization loop. Synthetic data only; no model payload, exporter integration, inference, GPU, or benchmark.

## Oracle and result

Added [`scripts/reference/q8_0_upstream_oracle.c`](../../scripts/reference/q8_0_upstream_oracle.c), a minimal C transcription of the pinned [`block_q8_0` layout](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-common.h#L2524-L2534) and [`dequantize_row_q8_0` loop](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L2951-L2969). The local pinned llama.cpp checkout was unavailable, so the complete upstream translation unit was not compiled. [`scripts/test_q8_0_upstream_oracle.py`](../../scripts/test_q8_0_upstream_oracle.py) compiles the fixture with GCC and compares 96 outputs across three synthetic blocks against `GGUF.read_f32`; all float32 outputs match exactly.

## Validation

- `python3 scripts/test_q8_0_upstream_oracle.py` — passed.
- `gcc -O2 -std=gnu11 -Wall -Wextra -Werror -c scripts/reference/q8_0_upstream_oracle.c -o /tmp/q8-oracle.o` — passed.
- `python3 scripts/test_gguf_float_read.py` — 6 decoder tests passed.
- Oracle SHA-256: `cbb75c511ad00e0fd3c68c44d0f0f16999bf7b06024f4e3d62ef1b5b6652e130`; test SHA-256: `00d9017315c1eda5e380c4664182bd550727fe607d37f4a2b3aed577a3edbb83`.

## Limits and next task

The oracle is a small compiled transcription of pinned upstream behavior, not a build of upstream `ggml-quants.c` itself. It validates synthetic Q8_0 block decoding, not quantized model quality or full converter compatibility. Next P1.28 can test lossless byte repacking from interleaved GGML Q8_0 blocks to the project's split-row Q8_0 layout, but must remain outside model export until architecture mapping is implemented.
