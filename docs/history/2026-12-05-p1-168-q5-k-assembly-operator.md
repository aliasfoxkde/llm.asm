# P1.168 baseline-safe Q5_K×Q8_K assembly row operator

## API

`q5_k_dot_q8_k_scalar_safe(q5_row, q8_blocks, nblocks, output)` is an ISA-independent SysV x86-64 function. It returns 0 on success and 1 for null pointers, zero blocks, or more than `UINT32_MAX` blocks. The caller supplies readable ranges of `nblocks * 176` bytes and `nblocks * 292` bytes plus one writable FP32 output. Pointers may be unaligned. Each pair of blocks represents 256 values. Q5_K uses GGML's 176-byte packed layout; Q8_K uses FP32 scale, 256 signed codes, and sixteen int16 sums. This row dot reads the scale and codes; it does not need the sums.

## Validation

- Synthetic one-, two-, and nine-block rows match the separate C Q5_K decoder/projection using Q8_K-dequantized activations exactly (`max error = 0`). Nine blocks exercise all eight scale/min groups and each high-bit plane.
- Null pointer, zero block count and over-limit block count calls return failure before reading inputs.
- Actual row 0 of the pinned model `output.weight` passes a fresh full-file SHA256 check, and its row SHA256 matches P1.165 evidence. The model-derived final activation is quantized to packed Q8_K; packed/dequantized values match the P1.166 projection path. Assembly and C both produce `23.174270629882812`; the 30-point softcap differs from pinned upstream token-0 logit by `1.3351e-5` (`0.005` limit).
- Both the assembly object and linked harness pass `audit_isa.py --no-avx`.
- Existing Qwen3 SAFE_CPU synthetic inference, Q4 scalar/thread-pool, and Q8 scalar/thread-pool tests pass. No performance measurement is claimed.

Evidence: [machine-readable actual-row result](evidence/2026-12-05-p1-168-q5-k-assembly-row.json), [actual-model command output](evidence/2026-12-05-p1-168-model-row-runtime.txt), [CPU regression output](evidence/2026-12-05-p1-168-cpu-regression.txt), [Python tests](evidence/2026-12-05-p1-168-python-tests.txt).

The layout/quantization basis is pinned upstream llama.cpp's [Q5_K×Q8_K generic CPU dot](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/quants.c#L819-L900), [Q5_K block dequantizer](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L1741-L1765), and [Q8_K reference quantizer](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c#L2784-L2823).

## Boundary

This is a tested math API, not model support. It is not connected to `.asmbin`, Qwen3 dispatch, Inkling tensor loading, an Inkling graph, adapters, or end-to-end generation. It has no threading or performance claim.

**Next:** P1.169 — add a bounded multirow matvec API that streams actual Q5_K rows and compares all unpadded output logits against the pinned upstream vector.
