# P1.376 — Layer-0 FFN post-convolution and residual output

The capture records the same-run MoE output, layer FFN residual input, four-tap convolution window and weights, raw convolution, reshaped convolution, scaled `ffn_out`, and `l_out`. The fixed eight-token prompt uses explicit positions 0–7 at visit 0/slot 0. T5500 execution was pinned to CPU0 with one inference and batch thread, `n_gpu_layers=0`, and empty `CUDA_VISIBLE_DEVICES`.

The source-pinned validator confirms zero initial history, the convolution window suffix equals the MoE output bitwise, and the ordered four-tap F32 convolution matches exactly across 18,432 outputs. Reshape preserves the convolution output bitwise. The `ffn_out` scale is `1/sqrt(5)`; ordered source arithmetic matches exactly. Finally, `l_out` equals the F32 residual sum of `ffn_input + ffn_out` bitwise.

- [Compressed trace](evidence/2026-12-07-p1-376-ffn-post-conv.tsv.gz), raw SHA-256 `e17e4e5f7d2d48e4a698753be27ea2ef2286027836fc360b8e8617ead9a02e76`.
- [Validation JSON](evidence/2026-12-07-p1-376-validation.json) and [T5500 state](evidence/2026-12-07-p1-376-t5500-state.json).
- Reproduction target: `make test-inkling-layer0-ffn-post-conv` with the pinned upstream build and model.

The C++ capture compiled using GCC 13.3 and `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`. The post-run sample showed GPU0 at 0% utilization with 14,855 MiB allocated and GPU1 at 0% with 0 MiB allocated. This task makes no full-model or throughput claim.

**Scope:** fixed prompt, initial cache and layer 0 only. It validates the CPU callback bridge from MoE output to `l_out`, not subsequent layers, recurrent state updates or full generation.


P1.377 has since validated the fixed-prompt transition into layer 1; layer-1 K/V convolution is the next recorded boundary.
