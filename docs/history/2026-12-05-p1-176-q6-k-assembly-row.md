# P1.176 — Baseline-safe Q6_K×Q8_K scalar row operator

**Date:** 2026-12-05  
**Status:** Complete for the standalone one-row scalar operator.

## Source audit

The existing Q6_K decoder uses 256 values per block and 210 packed bytes: 128 low-nibble bytes, 64 high-bit bytes, 16 signed scale bytes, and one FP16 block scale. The pinned GGML C transcription and Python decoder agree bitwise on multiblock fixtures; generic-reader shape and payload-length rejection tests pass. Q8_K activations use 292-byte blocks already checked by P1.170.

## Implementation

Added `q6_k_dot_q8_k_scalar_safe` in `shared/q6_k_matmul.asm`. It decodes the Q6_K six-bit signed code from low/high planes, applies the signed group scale and FP16 block scale, multiplies by packed Q8_K activations, and accumulates in ordered FP32. It uses the baseline x86-64 instruction set and rejects null pointers, zero blocks, null output, and over-limit block counts.

## Verification

- `make test-q6-kernel` passed synthetic 1-, 2-, and 9-block inputs.
- Assembly matched an independent ordered C projection oracle bit-for-bit. A Python FP64 dot over the existing Python Q6_K decoder and Q8_K packer also passed its declared tolerance.
- Invalid ABI cases rejected.
- Assembly object and harness passed `scripts/audit_isa.py --no-avx`.
- Existing `scripts/test_gguf_q6_k_oracle.py` and `scripts/test_gguf_q6_k_reader.py` passed.
- No model performance claim was made.

## Evidence

- [Kernel regression log](evidence/2026-12-05-p1-176-q6-k-kernel-regression.txt)
- [Decoder and reader regression log](evidence/2026-12-05-p1-176-q6-k-reader-regression.txt)
- [Assembly operator](../../shared/q6_k_matmul.asm)
- [C harness](../../01-qwen3-inference/test_q6_k_q8_k.c)
- [Independent ordered C oracle](../../scripts/reference/q6_k_projection_oracle.c)
- [Python verifier](../../scripts/test_q6_k_q8_k_assembly.py)
- [Existing Python Q6_K decoder](../../scripts/gguf_q6_k.py)

## Boundary and next task

This is a one-row math operator. It is not registered with an Inkling loader or graph, and no actual Q6_K activation/output parity has been established yet. Next, capture actual Q6_K graph projections with the pinned upstream callback, add a checked Q6_K typed range boundary, and validate the observed Q6_K matrix uses before claiming runtime support.
