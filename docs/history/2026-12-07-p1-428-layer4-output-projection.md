# P1.428 — Layer-4 attention output projection

**Date:** 2026-12-07. **Result:** the active Q5_K attention output projection passes on local and T5500 project CPU paths.

## Capture and projection results

The positioned CPU capture binds `blk.4.attn_output.weight` as Q5_K (GGML type 13), GGUF shape `[3072,2304]`, payload size 4,866,048 bytes and SHA-256 `5cda0c95093bdf09903b377aca5e15b363bddfc91e17facc8460565708f7c255`. All eight captured projection inputs match P1.427 gated attention bitwise. Across 18,432 outputs, local project Q5_K×Q8_K output differs from captured upstream output by at most `2.265e-6`, and from the independent decoded-weight/Q8_K F64 reference by at most `2.139e-6`. The T5500 project runner produces bitwise-identical output and Q8_K payloads.

## Execution and limits

Command: `make test-inkling-layer4-output-projection`. Capture ran on T5500 Xeon X5675 CPU0, one inference thread, with CUDA hidden. The baseline-safe project runner is built with AVX disabled and passed the ISA audit. GPU0 retained 14,855 MiB at 0% utilization; GPU1 was free at 0 MiB. No GPU compute was run.

This validates a fixed-prompt initial-state CPU graph slice only. Cache writeback, later visits, generation, complete model runtime, GPU execution and performance remain outside this task.

Evidence: [validation](evidence/2026-12-07-p1-428-validation.json), [capture](evidence/2026-12-07-p1-428-output-projection.tsv.gz), [T5500 state](evidence/2026-12-07-p1-428-t5500-state.txt), [capture](../../scripts/reference/inkling_layer4_output_projection_capture.cpp), [project runner](../../scripts/reference/qk_runtime_projection_runner.c), and [verifier](../../scripts/verify_inkling_layer4_output_projection.py).

**Next:** P1.429 — validate layer-4 attention post-convolution and residual.
