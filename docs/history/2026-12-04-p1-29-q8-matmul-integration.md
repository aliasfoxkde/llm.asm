# P1.29 — Repacked Q8 rows through project assembly matmul

- **Date:** 2026-12-04
- **Task ID:** P1.29
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Skills:** `task-execution`, `docs-maintenance`
- **Scope:** Feed synthetic GGUF-interleaved Q8 blocks through the repacker and existing project Q8 assembly matmul. No model payload, exporter integration, inference, GPU, or throughput benchmark.

## Implementation

Updated `scripts/test_math.py` to build synthetic source blocks in GGML interleaved form, repack them with [`repack_q8_0_split_rows`](../../scripts/repack_gguf_q8_0.py), and supply those bytes to the existing FP16-scale Q8 assembly matmul test. The independent NumPy reference still uses the same fixed quantized weights/scales and validates the actual assembly output.

The same validation found that `make test-math` only built the test binary. Added the missing recipe invocation so the target runs `scripts/test_math.py` after building.

## Validation

- `make test-math` — now executes and passes the full pure-assembly math suite. Q8 FP16-scale matmul maximum absolute error: `5.960e-07` against the declared `<1e-5` tolerance; detected `FAST_Q8=1` path.
- `python3 scripts/test_repack_gguf_q8_0.py` — 3 repacker tests passed.
- No `.asmbin` model, Inkling tensor payload, or GPU was used.

## Limits and next task

This validates a synthetic row through the existing kernel and test harness. It does not implement GGUF-to-`.asmbin` export or establish model quality/performance. Next P1.30 should define a generic one-tensor conversion artifact contract with explicit source shape/orientation and destination descriptor, still independent of the Inkling full-model loader.
