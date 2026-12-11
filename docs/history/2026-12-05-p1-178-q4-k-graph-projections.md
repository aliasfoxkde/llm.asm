# P1.178 — Validate all observed Q4_K graph projections

**Date:** 2026-12-05  
**Status:** Complete for fixed-prompt Q4_K projection coverage and the standalone typed row-range oracle.

## Source audit and implementation

The pinned GGML Q4_K block stores 256 values in 144 bytes: FP16 `d` and `dmin`, 12 packed scale/min bytes, and 128 nibble bytes. The repository's Q4_K decoder and compiled pinned-source dequantization transcription already match on multiblock fixtures and actual reader payloads. The P1.175 matrix map showed 30 Q4_K operations over 22 tensors, making this a higher-value next operator than unsupported formats with fewer graph uses.

Added baseline-safe `q4_k_dot_q8_k_scalar_safe`, an ordered scalar Q4_K×Q8_K row dot, plus an independent C projection oracle, a checked typed row-range API and a bounded runtime harness. The Q4_K activation is quantized by the existing assembly Q8_K quantizer and checked byte-for-byte against Python.

## Validation

Pinned CPU llama.cpp captured **30 Q4_K matrix uses across all 22/22 rank-2 Q4_K tensors** for `What is 1 + 1?`. Every tensor payload was streamed in chunks of at most 1,024 rows through the typed range API. Assembly and independent C results matched exactly; maximum absolute error against upstream was `1.3828277587890625e-5`, below the fixed `0.005` tolerance. Synthetic 1-, 2-, and 9-block rows matched the ordered C oracle exactly and the Python FP64 projection within tolerance. Wrong type/rank/size/range/payload and null arguments reject. Kernel and runtime harness passed the no-AVX audit. Q4_K decoder and generic-reader regressions passed; the existing Q5_K trace parser regression passed after extending the shared callback fixture.

## Evidence

- [Raw upstream graph trace](evidence/2026-12-05-p1-178-upstream-all-q4-projections.tsv)
- [Machine-readable validation](evidence/2026-12-05-p1-178-all-q4-projections.json)
- [Capture runtime log](evidence/2026-12-05-p1-178-upstream-capture-runtime.txt) and [build warnings](evidence/2026-12-05-p1-178-capture-build-warnings.txt)
- [Validation output](evidence/2026-12-05-p1-178-validation-runtime.txt), [kernel/runtime regression](evidence/2026-12-05-p1-178-kernel-runtime-tests.txt), and [parser tests](evidence/2026-12-05-p1-178-parser-tests.txt)
- [Q4_K decoder/oracle tests](evidence/2026-12-05-p1-178-q4-oracle-tests.txt), [reader tests](evidence/2026-12-05-p1-178-q4-reader-tests.txt), and [source hashes](evidence/2026-12-05-p1-178-source-hashes.txt)
- [Assembly operator](../../shared/q4_k_matmul.asm), [typed API](../../shared/inkling_q4_k_runtime.h), [projection verifier](../../scripts/test_inkling_all_q4_projections.py), and [pinned callback fixture](../../scripts/reference/inkling_q5_projection_trace.cpp)
- Pinned upstream [Q4_K block definition](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-common.h) and [dequantization](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-quants.c).

## Boundary and next task

This validates a standalone row/range operator against one fixed-prompt graph on the local CPU reference. It does not register GGUF loading, schedule the Inkling2Loop graph, handle recurrent state or adapters, generate tokens, validate semantic quality, benchmark target hardware, or establish GPU support. Next, P1.179 should select the next unsupported format from the captured graph map; IQ4_NL has 45 observed uses across 21 tensors and a source-backed reader oracle, while Q8_0 and F32 already have runtime paths.
