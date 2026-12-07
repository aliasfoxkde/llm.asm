# P1.411 — Layer-3 attention output projection

The T5500 capture ties its projection input to P1.410's gated output bitwise. `blk.3.attn_output.weight` is Q4_K with GGUF shape `[3072,2304]`, a 3,981,312-byte payload and SHA-256 recorded in the validation JSON. All 18,432 output values match an independent Q4_K decode/Q8_K activation dense F64 reference within `2.94e-7`. The project's scalar-safe Q4_K×Q8_K assembly runtime runs on the local host and T5500; both produce bitwise-identical outputs and packed activations, with maximum reference error `2.36e-6`. ISA audit found no AVX instructions.

- [Validation](evidence/2026-12-07-p1-411-validation.json), [compressed capture](evidence/2026-12-07-p1-411-output-projection.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-411-t5500-state.txt).
- Reproduce with `make test-inkling-layer3-output-projection`.
- Implementation: [capture](../../scripts/reference/inkling_layer3_output_projection_capture.cpp), [Q4_K assembly runner](../../scripts/reference/q4_k_runtime_projection_runner.c), and [validator](../../scripts/verify_inkling_layer3_output_projection.py).

This validates one fixed CPU projection boundary only; attention convolution, later layers, generation, GPU and throughput remain open.
