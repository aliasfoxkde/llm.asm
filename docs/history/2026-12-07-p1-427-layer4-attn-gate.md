# P1.427 — Layer-4 attention gate

**Date:** 2026-12-07. **Result:** the layer-4 gate projection, sigmoid and gated product pass against project and independent references.

## Capture and projection results

The pinned CPU graph capture records the layer-4 fused-attention output, gate input, gate preactivation, sigmoid and gated product for the fixed eight-token prompt at positions 0–7, visit 0/state slot 0. All 24,576 fused-attention values match P1.426 bitwise. The active `blk.4.attn_gate.weight` is Q5_K, GGUF shape `[2304,3072]`, payload size 4,866,048 bytes, payload SHA-256 `3dd7367bf9ab92359b7e3091e6552faf5e25ba0046ea99e76f44d15f7052da96`.

All eight gate-input rows were quantized through the project's Q8_K packer and projected with the project Q5_K CPU kernel. The 24,576 outputs differ from captured preactivation by at most `1.335144e-5`; the independent Q5_K decode × Q8_K F64 reference differs by at most `1.343745e-5` (limit `5e-3`). Source-ordered sigmoid maximum absolute error is `5.960464e-8` (limit `1e-7`); the gated multiplication is bitwise exact.

## Execution and limits

Command: `make test-inkling-layer4-attn-gate`. Capture ran on the T5500 Xeon X5675 with CPU affinity pinned to CPU0, one GGML inference thread and CUDA hidden. At the recorded post-run snapshot GPU0 retained its 14,855 MiB user allocation; GPU1 was free at 0 MiB. No GPU compute was run. The local C runner uses the project's Q5_K kernel and is built with AVX disabled. Python/NumPy is only the offline trace and independent-reference harness; model graph capture is C++/GGML and the projection implementation is project C/NASM.

This validates a fixed-prompt initial-state CPU graph slice only. It does not validate cache writeback, later recurrent visits, generation, complete model runtime, GPU execution or performance.

Evidence: [validation](evidence/2026-12-07-p1-427-validation.json), [capture](evidence/2026-12-07-p1-427-attn-gate.tsv.gz), [T5500 state](evidence/2026-12-07-p1-427-t5500-state.txt), and [capture/verifier](../../scripts/reference/inkling_layer4_attn_gate_capture.cpp).

**Next:** P1.428 — validate the layer-4 attention output projection.
