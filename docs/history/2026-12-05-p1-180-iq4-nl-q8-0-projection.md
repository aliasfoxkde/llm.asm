# P1.180 — Validate IQ4_NL expert projections with Q8_0 activations

**Date:** 2026-12-05  
**Status:** Complete for baseline-safe IQ4_NL×Q8_0 row arithmetic and the captured final-token expert routes.

## Implementation

Added `iq4_nl_dot_q8_0_scalar_safe`, following pinned GGML's 32-value IQ4_NL×Q8_0 dot: decode IQ4_NL lookup codes, accumulate low/high integer products per block, combine the two FP16 scales, and add the scaled block dot in graph-compatible order. Added `inkling_iq4_nl_project_range` for bounded rank-2 expert slices and `inkling_iq4_nl_quantize_q8_0`, a baseline-safe scalar activation packer following the pinned Q8_0 reference quantizer. The caller must verify the parent rank-3 tensor and expert offset; this API does not parse GGUF.

The Q8_0 packer is compared byte-for-byte against a separate C transcription of the pinned source and a Python implementation. The assembly row operator is compared against a separate ordered C dot oracle.

## Model-derived validation

Used the P1.179 capture from pinned llama.cpp revision `171527522610996f5f0acf12334e185156ca8f44`, model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`, and prompt `What is 1 + 1?`. Validated **all 360 selected expert routes across all 45 IQ4_NL `MUL_MAT_ID` nodes and all 21 rank-3 source tensors** for the final prompt token. Q8_0 blocks (32 values, 34 bytes) matched the C reference and Python byte-for-byte. Assembly/C maximum absolute error was zero; maximum difference from upstream was `7.152557373046875e-7`, below the fixed `0.005` tolerance. Selected expert rows were streamed in 1,024-row chunks; the largest row payload was 663,552 bytes. The kernel and harness passed the no-AVX audit.

The Q4_K/Q5_K/Q6_K regression targets and IQ4_NL decoder/reader suites also passed. No performance claim was made.

## Evidence

- [P1.179 upstream route capture](evidence/2026-12-05-p1-179-iq4-nl-moe-last-token.tsv) and [route audit](evidence/2026-12-05-p1-179-iq4-nl-moe-route-audit.json)
- [Machine-readable projection validation](evidence/2026-12-05-p1-180-iq4-nl-moe-projection.json) and [runtime output](evidence/2026-12-05-p1-180-model-validation-runtime.txt)
- [IQ4_NL operator and quantizer tests](evidence/2026-12-05-p1-180-iq4-nl-operator-tests.txt)
- [IQ4_NL decoder/oracle](evidence/2026-12-05-p1-180-iq4-nl-decoder-oracle-tests.txt) and [reader regressions](evidence/2026-12-05-p1-180-iq4-nl-reader-tests.txt)
- [Q4_K/Q5_K/Q6_K regressions](evidence/2026-12-05-p1-180-q4-q5-q6-regressions.txt) and [source/model hashes](evidence/2026-12-05-p1-180-source-hashes.txt)
- [Pinned Q8_0 reference quantizer source excerpt](evidence/2026-12-05-p1-180-q8-0-quantizer-source.txt)
- [Assembly row operator](../../shared/iq4_nl_matmul.asm), [typed API](../../shared/inkling_iq4_nl_runtime.h), [runtime implementation](../../shared/inkling_iq4_nl_runtime.c), [pinned-source C oracle/quantizer](../../scripts/reference/iq4_nl_q8_0_oracle.c), and [actual-route verifier](../../scripts/verify_inkling_iq4_nl_moe_projection.py)

## Boundary and next task

This validates individual selected expert projections from one fixed prompt's final token on the local CPU reference. It does not implement the `MUL_MAT_ID` scheduler, sparse expert routing, GGUF/sidecar loading, Inkling loop state, adapter execution, full token generation, semantic quality, target-system performance or GPU support. Next P1.181: use the now-validated IQ4_NL expert row path to design and test the indexed expert dispatch contract against upstream selected-expert ordering and output assembly, without changing Qwen3 `.asmbin` behavior.
