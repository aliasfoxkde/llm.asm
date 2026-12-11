# P1.405 — Layer-3 Q/K/V projections

The T5500 CPU capture ties all three projection inputs to P1.404 and identifies the active tensors as Q4_K: Q `[2304,3072]`, K/V `[2304,1024]`. The project scalar-safe Q4_K×Q8_K assembly runner produced all rows for all eight prompt tokens; its packed Q8_K payloads match the independent packer. Dense F64 references over independently decoded Q4_K weights differ by at most `8.99e-6` for Q, `8.51e-6` for K and `1.35e-5` for V. Assembly/upstream maximum differences are `8.58e-6`, `8.58e-6` and `1.34e-5`. ISA audit found no AVX instructions in the runtime runner or Q4_K kernel.

- [Validation](evidence/2026-12-07-p1-405-validation.json), [compressed capture](evidence/2026-12-07-p1-405-qkv-projection.tsv.gz), and [T5500/GPU state](evidence/2026-12-07-p1-405-t5500-state.txt).
- Reproduce with `make test-inkling-layer3-qkv-projection`.
- Implementation: [graph/weight capture](../../scripts/reference/inkling_layer3_qkv_projection_capture.cpp), [project assembly runner](../../01-qwen3-inference/test_inkling_layer3_qkv_projection.c), and [validator](../../scripts/verify_inkling_layer3_qkv_projection.py).

This validates fixed-prompt CPU projection boundaries only; recurrent cache updates, later attention stages, generation, GPU execution and throughput remain open.
