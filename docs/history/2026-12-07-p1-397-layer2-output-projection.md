# P1.397 — Layer-2 attention output projection

The T5500 same-run trace ties the P1.396 gated attention output bitwise to the input of `blk.2.attn_output.weight`. The active model tensor is Q5_K, GGUF shape `[3072,2304]`, with a 4,866,048-byte payload and SHA-256 `b5f3e9fcc711dd5a48873f39dd52d7c6785b813ee2695d878690503716d58094`.

All 18,432 output values match an independent Q5_K decode and Q8_K activation reference with maximum error `2.821254714291399e-7` (limit `0.005`). The project's baseline-safe Q5_K×Q8_K assembly runtime was run on both hosts. Both produce identical packed Q8_K activations and bitwise-identical projection outputs; the maximum assembly/reference error is `1.5916817823757867e-6`, and the local assembly/T5500 assembly difference is zero. ISA audits found no VEX/AVX instructions. The assembly objects now mark the stack non-executable; both linked runners report `RW` without execute permission for `GNU_STACK`.

- [Validation JSON](evidence/2026-12-07-p1-397-validation.json), [compressed graph capture](evidence/2026-12-07-p1-397-output-projection.tsv.gz), and [host/GPU state](evidence/2026-12-07-p1-397-t5500-state.txt).
- Reproduce with `make test-inkling-layer2-output-projection`. The target runs the CPU graph capture on T5500, the baseline-safe assembly projection on both hosts, and no-AVX audits.
- Implementation: [C++ graph capture](../../scripts/reference/inkling_layer2_output_projection_capture.cpp), [Q5_K runtime runner](../../scripts/reference/q5_k_runtime_projection_runner.c), and [independent validator](../../scripts/verify_inkling_layer2_output_projection.py).

This validates one fixed prompt and initial state only. No full graph runtime, cache mutation, generation, GPU execution or performance claim is made.
