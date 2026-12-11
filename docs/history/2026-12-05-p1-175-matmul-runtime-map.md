# P1.175 — Map actual Inkling graph matrix operations to runtime formats

**Date:** 2026-12-05  
**Status:** Complete for matrix-operation metadata observed in one pinned CPU prompt graph.

## Scope

Extended the pinned llama.cpp scheduler callback to record metadata for every `GGML_OP_MUL_MAT` and `GGML_OP_MUL_MAT_ID` without requesting node evaluation or changing graph execution boundaries. The capture records graph order, source weight name/type/dimensions, input type/dimensions, and output type/dimensions. The verifier maps named sources to the pinned 704-record GGUF catalog and rejects type/shape mismatches; temporary FP32 nodes are classified separately.

## Findings

- The fixed prompt produced **1,073** matrix operations: 977 `MUL_MAT` and 96 `MUL_MAT_ID`.
- **785** uses came from **393** named source tensors; 288 uses came from generated FP32 intermediates.
- Source tensor operations span 15 GGML type IDs: F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, BF16 and Q2_0.
- Every named tensor use matches the pinned GGUF type ID and shape. The current Qwen3 `.asmbin` path directly describes F32, Q4_0 and Q8_0 only, and does not register an Inkling graph. P1.172’s Q5_K API is a standalone validation boundary, not model runtime registration.
- Q6_K has the highest non-F32 operator coverage: 119 operations across 49 distinct source tensors. It is the next format candidate after its source decoder/oracles are reviewed.

## Verification

Five metadata parser/classification tests passed. The source model SHA was revalidated through `VerifiedTensorPayloads`; the runtime trace is pinned to llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`. This is graph metadata evidence only—no matrix output was captured and no performance benchmark or support claim was made.

## Evidence

- [Raw graph metadata trace](evidence/2026-12-05-p1-175-upstream-matmul-metadata.tsv)
- [Machine-readable runtime coverage map](evidence/2026-12-05-p1-175-matmul-runtime-map.json)
- [Verifier output](evidence/2026-12-05-p1-175-matmul-runtime-map-validation.txt)
- [Pinned runtime log](evidence/2026-12-05-p1-175-matmul-metadata-runtime.txt)
- [Build/run provenance](evidence/2026-12-05-p1-175-matmul-capture-build.txt)
- [Capture fixture](../../scripts/reference/inkling_q5_projection_trace.cpp)
- [Verifier](../../scripts/test_inkling_matmul_metadata.py) · [Unit tests](../../scripts/test_inkling_matmul_metadata_unit.py)
- [`.asmbin` tensor-format declarations](../../scripts/asmbin_metadata.py)

## Boundary and next task

This maps one prompt’s matmul source types and dimensions; it does not validate operator numerics, activate a model loader, or implement graph/state execution. Next, audit the existing Q6_K block decoder and independent C oracle, then implement a baseline-safe Q6_K×Q8_K row operator only after confirming the row-block contract and invalid-input tests.
