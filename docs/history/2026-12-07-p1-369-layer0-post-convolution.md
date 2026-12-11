# P1.369 — Layer-0 post-projection convolution and `attn_out`

The corrected capture explicitly sets token positions 0–7; the zero-position predecessor is preserved as [superseded evidence](evidence/2026-12-07-p1-369-post-conv-zero-position-superseded.tsv.gz). Captured the full layer-0 attention boundary through the source `cb(cur, "attn_out", il)` callback in one fixed-prompt CPU run. The observed chain is projection `node_75` → causal `SSM_CONV` `node_84` → residual add `node_86` → scaled callback output `ffn_inp-0`. Source inspection at pinned llama.cpp revision `171527522610996f5f0acf12334e185156ca8f44` confirms that the post-convolution uses the four-tap `attn_post_conv.weight`, adds the projected input, and scales by `1/sqrt(n_conv+1)` because the dynamic convolution is null for this attention path.

For visit 0/state slot 0, the first three history taps were exactly zero. The remaining eight positions of the captured convolution window match the same-run Q6_K projection output bitwise. An independent ordered F32 scalar implementation of GGML `SSM_CONV`, followed by reshape, residual addition and the captured source scale, matched all 18,432 values exactly (maximum absolute error `0.0`, acceptance limit `2e-6`).

- [Validation JSON](evidence/2026-12-07-p1-369-validation.json)
- [T5500 capture state](evidence/2026-12-07-p1-369-t5500-state.json)
- [Compressed same-run graph trace](evidence/2026-12-07-p1-369-post-conv.tsv.gz)
- [Capture source](../../scripts/reference/inkling_layer0_post_conv_capture.cpp)
- [Validator](../../scripts/verify_inkling_layer0_post_conv.py)
- Pinned source files: `src/models/inkling2.cpp` and `ggml/src/ggml-cpu/ops.cpp` at llama.cpp revision `171527522610996f5f0acf12334e185156ca8f44`.
- [Build/capture/validation targets](../../Makefile)

The C++ tracer compiled on T5500 with GCC 13.3 and `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`; it ran on CPU0 with one thread, `n_gpu_layers=0` and empty `CUDA_VISIBLE_DEVICES`. GPU1 remained at 0 MiB, while GPU0 retained 14,855 MiB. This was a correctness capture, not a benchmark.

**Scope:** one eight-token fixed prompt and initial state only. This validates the initial history and output boundary; it does not validate subsequent-token state mutation, full-model generation, assembly integration, GPU execution or performance.

**Next atomic work:** P1.371 — rerun this chain with explicit token positions and validate every downstream reference.
