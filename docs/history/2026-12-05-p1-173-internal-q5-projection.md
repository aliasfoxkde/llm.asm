# P1.173 — Validate a real internal Q5_K projection

**Date:** 2026-12-05  
**Status:** Complete for one actual `blk.0.attn_gate.weight` projection and the fixed prompt.

## Scope

Extended the pinned llama.cpp CPU reference with a `ggml_backend_sched_eval_callback` fixture. The callback selects the actual `MUL_MAT` node whose source weight is named `blk.0.attn_gate.weight`, then captures that node's immediate FP32 input and evaluated output for the final prompt token. This avoids inferring the projection input from a layer boundary.

A Python verifier checks the captured trace schema, pinned model/tensor identity, exact Q5_K type and dimensions, reads the tensor through the validated GGUF tensor-view reader, packs the activation with the assembly Q8_K quantizer (byte-checked against Python), and runs all 3,072 rows through the typed Q5_K row-range API. It compares both the independent C oracle and llama.cpp's captured projection output.

## Verification

- Pinned llama.cpp source commit: `171527522610996f5f0acf12334e185156ca8f44`; CPU-only, one thread, fixed prompt `What is 1 + 1?`.
- Captured tensor: `blk.0.attn_gate.weight`, GGML type ID 13 (Q5_K), GGUF shape `[2304, 3072]`; captured 2,304-value immediate input and 3,072-value evaluated projection output.
- The verified source model SHA-256 and the complete 4,866,048-byte Q5_K tensor payload were checked. Activation SHA-256: `d4ea6aa9348b27dc47aa11a276e2f3bdcdebf2a70c18dac5921c15f9563ef924`.
- Assembly and C projection results match exactly. Maximum absolute error against the captured upstream projection output is `1.430511e-5`, below the declared `0.005` limit.
- Three trace-parser tests passed. Q5_K row, matvec and Q8_K quantizer suites passed; the assembly object and harness pass the no-AVX audit.
- No full Inkling graph, adapter, generation, quality suite, or performance benchmark is claimed.

## Evidence

- [Raw upstream projection trace](evidence/2026-12-05-p1-173-upstream-q5-projection-trace.tsv)
- [Machine-readable validation](evidence/2026-12-05-p1-173-internal-q5-projection.json)
- [Verifier output](evidence/2026-12-05-p1-173-internal-q5-projection-runtime.txt)
- [Upstream capture runtime log](evidence/2026-12-05-p1-173-upstream-trace-runtime.txt)
- [Build/provenance record](evidence/2026-12-05-p1-173-capture-build.txt)
- [Operator regression log](evidence/2026-12-05-p1-173-operator-regression.txt) · [trace parser unit tests](evidence/2026-12-05-p1-173-trace-parser-tests.txt)
- [Pinned llama.cpp callback fixture](../../scripts/reference/inkling_q5_projection_trace.cpp)
- [Verifier and parser tests](../../scripts/test_inkling_q5_projection_trace.py) · [unit tests](../../scripts/test_inkling_q5_projection_trace_unit.py)
- [Typed Q5_K API](../../shared/inkling_q5_k_runtime.h)

## Boundary and next task

This validates one internal matrix-vector projection from the upstream graph and the assembly operator. It does not establish runtime graph scheduling, multi-token or loop-pass state, the other tensor formats/operators, adapters, or model support. Next, capture all Q5_K projection uses for the first prompt through the same pinned backend callback in one run and validate each observed operation against the typed API; preserve occurrence order for the shared loop layers.
