# P1.391 — Layer-2 Q/K/V quantized projections

The same fixed-prompt CPU run captures all three layer-2 projection inputs and outputs, checks callback coverage at 1/1 per projection, and exports the active GGUF tensor payloads. Their contracts are Q=`blk.2.attn_q.weight` Q6_K `[2304,3072]`, K=`blk.2.attn_k.weight` Q5_K `[2304,1024]`, and V=`blk.2.attn_v.weight` Q8_0 `[2304,1024]`. Each captured input matches its P1.390 mixer boundary bitwise.

For Q and K, baseline-safe assembly quantizes each of the eight inputs to Q8_K and runs the existing Q6_K/Q5_K projection APIs. All 32,768 outputs match upstream within `1.15e-5`; independent F64 references over decoded weights and quantized activations differ by at most `1.21e-5`. The assembly Q8_K payloads match the independent Python packer byte-for-byte.

For V, the baseline-safe Q8_0×F32 assembly path matches its dense F64 reference within `3.01e-6`. Upstream uses Q8_0×Q8_0, and its outputs match an independent Q8_0 activation-quantized reference within `3.35e-6`. The maximum difference between those paths is `0.0278`, explained by the activation quantization delta with a residual of `3.76e-6`. This distinction is recorded rather than counted as exact path parity.

- [Compressed capture](evidence/2026-12-07-p1-391-layer2-qkv-projection.tsv.gz), [validation JSON](evidence/2026-12-07-p1-391-validation.json), and [T5500 state](evidence/2026-12-07-p1-391-t5500-state.txt).
- Reproduce with `make test-inkling-layer2-qkv-projection`; the target builds the pinned upstream capture with strict warnings, extracts active weights, checks the baseline-safe executable for AVX instructions, and validates the archived graph boundary and projection arithmetic.
- Capture implementation: [C++ graph callback](../../scripts/reference/inkling_layer2_qkv_projection_capture.cpp); offline arithmetic/boundary validator: [Python](../../scripts/verify_inkling_layer2_qkv_projection.py); baseline-safe test harness: [C](../../01-qwen3-inference/test_inkling_layer2_qkv_projection.c).

The capture used T5500 CPU0 with one inference thread, one batch thread, GPU layers disabled, and an empty `CUDA_VISIBLE_DEVICES`. Post-run GPU0 was at 0% with 14,855 MiB allocated by another process; GPU1 was at 0% with 0 MiB allocated. This validates only the fixed eight-token projection boundary and operators; it does not validate Q clipping, K/V convolution, fused attention, cache updates, later layers, generation, GPU execution, or performance.
