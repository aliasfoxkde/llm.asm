# GPU route audit — current-source Volta rebuild

**Date:** 2026-12-08 UTC.
**Task:** P2.13 regression follow-up.
**Source:** branch `planning/inkling-cpu-quant-hybrid-autotune`, start commit `52d20dd`.
**Result:** current-branch Volta route rebuilt and completed bounded Qwen3 inference on T5500 GPU1. P2.13 remains partial.

## Audit and route result

The documented CC7 route is `make gpu-volta` followed by execution with `CUDA_VISIBLE_DEVICES=1` on T5500, protected by `/home/mkinney/LLM/.gpu.lock`. The build host has no `libcuda.so.1`, so the full local target correctly stops at its explicit driver-library check. The same current-branch NASM host objects and PTX were transferred to T5500 and linked there against its installed Driver API library. `ldd` resolved `libcuda.so.1`, `libm`, `libc`, `libdl`, `libpthread`, and `librt` with no missing dependencies.

Fresh PTX is byte-identical to the earlier tested module (SHA-256 `093cf5ba5f83e66fd26489fef214f034679ff4be17d308eae2d53fab121a6397`). The current-source production binary SHA-256 is `3550c15dea4eec734bfd8ed9a2f77d17b01ee71d8aff48465c2cf3e5e1a271c0`. It loaded the pinned Qwen3-0.6B Q8_0 `.asmbin` (SHA-256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`) on GPU1, processed the same 22 prompt token IDs as the P2.9 comparison, and generated token `70293`, matching the recorded CPU/GPU top-1. One bounded run measured 547.07 tok/s prefill for 22 tokens; its one-token decode timing is not a throughput baseline.

## Hardware guard and results

- Before: GPU0 `0000:03:00.0`, 14,855 MiB, 0%; GPU1 `0000:04:00.0`, 0 MiB, 0%.
- Runtime selected visible ordinal 0 only after `CUDA_VISIBLE_DEVICES=1`; this mapped to physical GPU1, Tesla V100-SXM2-16GB, CC7.0.
- After: GPU0 remained at 14,855 MiB / 0%; GPU1 returned to 0 MiB. The configured 150 W limit was unchanged; sampled temperature was 44°C.
- No GPU0 context was selected. No sustained or dual-GPU load ran.

Raw command output and hashes: [current-source evidence](evidence/2026-12-08-gpu-route-current-source/).

## Validation

- `make test-volta-ptx-extraction`: 5 extractor and 3 builder tests passed.
- `make -B gpu-volta`: all NASM host objects assembled and PTX generated; local link was blocked only by absent `libcuda.so.1`. Remote link against the T5500 driver succeeded.
- Current-source binary/model one-token T5500 GPU1 execution: passed; generated token `70293`.
- Fresh physical GPU1 operator recheck: Q8 matvec max absolute/relative errors `1.1097636e-06` / `7.6224842e-07`; ternary DP4A matvec and 3-token batched matmul max absolute error `0.00012207031`; all passed independent CPU oracles.

This validates route selection, current-source build/link, model load, bounded Qwen3 execution and the three tested operators. It does not close quiet-host repeated throughput, long-context/KV variants, ternary full-model, reliability, RTX, Qwen4/Inkling or multi-GPU coverage.
