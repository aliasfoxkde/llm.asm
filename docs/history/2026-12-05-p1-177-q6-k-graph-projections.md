# P1.177 — Validate all observed Q6_K graph projections

**Date:** 2026-12-05  
**Status:** Complete for the fixed-prompt Q6_K projection coverage and typed row-range oracle.

## Work

Extended the pinned llama.cpp evaluation callback with an all-Q6_K capture mode, retaining graph order, repeated loop uses, immediate FP32 activation and upstream output. Added `inkling_q6_k_project_range`, a checked typed view for rank-2 Q6_K tensors and bounded row payloads. The API validates type, rank, block alignment, tensor/payload byte sizes, Q8_K block count and global row bounds before invoking the baseline-safe scalar row operator.

## Evidence and result

For pinned llama.cpp revision `171527522610996f5f0acf12334e185156ca8f44`, model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`, and prompt `What is 1 + 1?`, upstream captured **119 Q6_K matrix uses across all 49/49 rank-2 Q6_K tensors**. Captured activations were quantized by the existing assembly Q8_K quantizer and byte-checked against Python. Every source tensor was streamed in row chunks of at most 1,024 rows (maximum payload 2,580,480 bytes). The typed assembly API and independent ordered C oracle matched exactly; maximum absolute error against pinned upstream was `1.3113021850585938e-5`, below the predeclared `0.005` tolerance.

The checked path rejects wrong type/rank, tensor size mismatch, invalid row ranges, payload-size mismatch, and null arguments. The runtime harness passes the no-AVX audit. Q6_K decoder/oracle and generic-reader regression suites pass.

## Evidence files

- [Raw upstream graph trace](evidence/2026-12-05-p1-177-upstream-all-q6-projections.tsv)
- [Machine-readable validation](evidence/2026-12-05-p1-177-all-q6-projections.json)
- [Capture runtime log](evidence/2026-12-05-p1-177-upstream-capture-runtime.txt)
- [Capture compiler warnings](evidence/2026-12-05-p1-177-capture-build-warnings.txt)
- [Validation command output](evidence/2026-12-05-p1-177-validation-runtime.txt)
- [Runtime/kernel regression](evidence/2026-12-05-p1-177-kernel-runtime-tests.txt)
- [Parser tests](evidence/2026-12-05-p1-177-parser-tests.txt)
- [Q6_K decoder/oracle tests](evidence/2026-12-05-p1-177-q6-oracle-tests.txt) and [reader tests](evidence/2026-12-05-p1-177-q6-reader-tests.txt)
- [Capture fixture](../../scripts/reference/inkling_q5_projection_trace.cpp)
- [Typed Q6_K API](../../shared/inkling_q6_k_runtime.h) and [implementation](../../shared/inkling_q6_k_runtime.c)
- [Projection verifier](../../scripts/test_inkling_all_q6_projections.py) and [parser tests](../../scripts/test_inkling_all_q6_projections_unit.py)

## Boundary and next work

This proves bounded Q6_K projection arithmetic for one fixed prompt on the local CPU reference, including every Q6_K tensor observed in that graph. It does not add GGUF/sidecar loading, Inkling graph scheduling/state, adapter execution, token generation, semantic quality, target-system performance, GPU execution, or a full `llm.asm` Inkling runtime. Next: use the P1.175 type/use map to pick the next unsupported source format with a concrete graph-use oracle, then establish its decoder/operator boundary before implementing it.
