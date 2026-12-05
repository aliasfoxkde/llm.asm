# P1.172 — Typed Q5_K row-range operator boundary

**Date:** 2026-12-05  
**Status:** Complete for the bounded operator boundary; this does not implement GGUF loading or an Inkling graph.

## Scope

Added `inkling_q5_k_project_range` as a C boundary between an architecture-specific loader and the existing baseline-safe Q5_K×Q8_K assembly matvec. It accepts a typed view containing raw GGML type ID, rank, GGUF-order dimensions, full tensor byte size, global row range, and the corresponding bounded payload range. It rejects unsupported type/rank, non-block-aligned width, inconsistent full/payload byte sizes, invalid Q8 block count, and out-of-range rows before calling assembly.

The caller remains responsible for validating source GGUF identity, the sidecar/tensor descriptor, and that the supplied row payload came from the declared global range. No changes were made to the Qwen3 `.asmbin` format or dispatcher.

## Verification

- `make test-q5-matvec` passed synthetic full-range, nonzero-start, and one-row-tail cases through the typed C API; assembly and C reference results matched exactly.
- Invalid API cases rejected null pointers, wrong GGML type, wrong rank, non-block-aligned width, payload byte-size mismatch, and out-of-range rows.
- The full pinned IQ3_S output projection passed through the typed-view API using 1,024-row bounded payloads: all 200,058 outputs matched the C reference exactly, and the maximum softcapped error against pinned upstream remained `4.005432e-5`.
- The object and harness passed the no-AVX audit.
- `git diff --check` and documentation checks passed.

## Evidence

- [Machine-readable actual-model and synthetic result](evidence/2026-12-05-p1-172-q5-k-runtime-view.json)
- [Runtime transcript](evidence/2026-12-05-p1-172-q5-k-runtime-view-runtime.txt)
- [C API header](../../shared/inkling_q5_k_runtime.h)
- [C API implementation](../../shared/inkling_q5_k_runtime.c)
- [Harness and verifier](../../01-qwen3-inference/test_q5_k_q8_k.c) · [Python streaming verifier](../../scripts/test_q5_k_q8_k_matvec.py)

## Boundary and next task

This API consumes a caller-validated payload range; it does not open GGUF, validate sidecar files itself, decode any other tensor format, load model state, execute Inkling2Loop, apply adapters, or generate tokens. The next useful task is to inspect pinned upstream instrumentation and capture the immediate input to one real internal Q5_K projection, then compare that one tensor projection against upstream before designing graph wiring. Do not claim Inkling model support from this output-head boundary.
