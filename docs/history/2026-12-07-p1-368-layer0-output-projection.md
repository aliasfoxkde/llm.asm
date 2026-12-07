# P1.368 — Layer-0 Q6_K output projection validation

The corrected capture explicitly sets token positions 0–7; the zero-position predecessor is preserved as [superseded evidence](evidence/2026-12-07-p1-368-layer0-output-projection-zero-position-superseded.tsv.gz). Captured the layer-0 fused attention, Q5_K gate, sigmoid, gated product and Q6_K attention output projection from one fixed-prompt CPU execution. The projection input (`node_74`) is bitwise identical to the captured gated product; the projection output is `node_75`. The active weight binding is `blk.0.attn_output.weight`, GGML Q6_K, GGUF shape `[3072,2304]`.

The 5,806,080-byte active weight payload was extracted from the loaded model tensor, SHA-256 `ee7409ddb20414d4a383f06f572c61a90f215f1df5c56df2ef250d9ae05e72c8`. Each of the eight captured activation rows was quantized by the source-compatible Q8_K packer, dequantized independently, and multiplied against independently decoded Q6_K weights using an F64 dense reference. Across 18,432 output values, maximum absolute error was `7.672688e-8`, below the `0.005` acceptance limit.

- [Validation JSON](evidence/2026-12-07-p1-368-validation.json)
- [T5500 capture state](evidence/2026-12-07-p1-368-t5500-state.json)
- [Compressed same-run graph trace](evidence/2026-12-07-p1-368-layer0-output-projection.tsv.gz)
- [Capture source](../../scripts/reference/inkling_layer0_output_projection_capture.cpp)
- [Validator](../../scripts/verify_inkling_layer0_output_projection.py)
- [Make build/capture/validation targets](../../Makefile)

The tracer compiled on T5500 with GCC 13.3 and `-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`. It ran on CPU0 with one thread, `n_gpu_layers=0`, and an empty `CUDA_VISIBLE_DEVICES`. GPU1 remained at 0 MiB after capture while GPU0 retained 14,855 MiB. This was a correctness capture, not a benchmark.

**Scope:** one fixed prompt, eight-token batch, initial cache state and the layer-0 projection boundary. It does not validate the following stateful convolution/output bridge, full-model generation, optimized assembly integration, GPU execution or performance. The P1.177 projection activation now matches the explicitly positioned same-run input within 3.82e-6; the prior large difference came from unset extended-batch positions.

**Next atomic work:** P1.369 — capture and validate the layer-0 post-projection convolution output and exact bridge into `attn_out`, preserving state/slot identity and deriving the oracle from pinned upstream source.
