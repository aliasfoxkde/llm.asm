# Pinned Inkling2Loop state-layout source audit

**Date:** 2026-12-05  
**Upstream:** `ggml-org/llama.cpp` commit `171527522610996f5f0acf12334e185156ca8f44`.  
**Scope:** derive model-level cache geometry and separate it from context-time capacity and dtype choices. This is source research, not runtime support.

## Source findings

- [`inkling2-loop.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp#L21-L35) allocates `n_phys + (passes - 1) * loop_width` logical layer/cache slots and copies physical layer hparams into the extra slots. Its `post_arch_tensors` aliases the physical model layer weights while each slot retains its own KV and convolution state ([lines 57–61](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp#L57-L61)). P1.187/P1.188 produce those 48 visit/state IDs for the pinned model.
- [`inkling2.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L54-L69) derives short-convolution channels as `max_layer(2 * n_embd_k_gqa + 2 * n_embd)`, bounds `channels * (l_cache - 1)` to uint32, and stores the maximum as `n_sconv_channels`. The graph reads recurrent state for each logical layer slot and reshapes history to `[l_cache - 1, n_sconv_channels, n_sequences]` ([lines 253–270](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L253-L270)).
- [`llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-model.cpp#L3319-L3371) explicitly includes every Inkling layer in both attention and recurrent memory. It selects F32 for recurrent R/S and `max(1, n_seq_max)` recurrent cells, with `n_rs_seq` additional snapshot planes. This is why the layout contains both attention and convolution state for each visit.
- [`llama-memory-recurrent.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-memory-recurrent.cpp#L97-L105) allocates R as `(n_embd_r, rows)`, where `rows = mem_size * (1 + n_rs_seq)` when replay is disabled. For Inkling, `n_embd_r = n_sconv_channels * (l_cache - 1)` per [`llama-hparams.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-hparams.cpp#L196-L228).
- [`llama-kv-cache-iswa.cpp`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-kv-cache-iswa.cpp#L64-L95) splits full-attention and SWA slots. Its SWA capacity is `PAD(min(kv_size, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)`, unless `swa_full` selects `kv_size`. The K/V cache dtypes and context capacities are request/runtime parameters, so the model-level contract reports K/V elements rather than pretending to know allocated bytes.

## Pinned IQ3_S dimensions

The validated metadata has 24 physical layers, hidden width 2304, 8 KV heads of width 128, `shortconv.l_cache = 4`, a repeating five-SWA/one-full pattern, and the 6–18 three-pass loop. The 48 visits therefore contain 8 full-attention slots and 40 SWA slots.

The largest short-convolution channel width is `2*(8*128) + 2*2304 = 6656`. The recurrent R history is `6656*(4-1) = 19968` F32 elements per slot, or 79,872 bytes/slot. At one sequence with no rollback snapshots, all 48 slots require 3,833,856 R-state bytes. Per KV cell, the eight full-attention slots account for 16,384 K+V elements, and the 40 SWA slots account for 81,920 K+V elements.

The executable calculator and deterministic malformed-input/capacity tests are [here](../../scripts/inkling_state_layout.py), [here](../../scripts/test_inkling_state_layout.py), and in the [P1.189 test log](../history/evidence/2026-12-05-p1-189-state-layout-tests.txt). Values are source-derived geometry only; no memory was allocated and no operator was executed.
