# P2.13a — Pin the T5500 Volta route to GPU1 by UUID

**Date:** 2026-12-08 UTC  
**Status:** passed for module JIT, three operator oracles, and one bounded model inference  
**Source:** `planning/inkling-cpu-quant-hybrid-autotune`; route implementation source commit `52d20dd6e0d630c5b078e019f019f3c354e0cacb` (the current branch changes after it were documentation-only for this route).

## Route finding and correction

The NASM host selects CUDA Driver API ordinal 0. On a dual-GPU host, this is only safe when the process environment filters the device list. NVIDIA documents that `CUDA_VISIBLE_DEVICES` controls visibility and enumeration order; selecting one GPU UUID makes that device visible as ordinal 0. `cuDeviceGet` accepts ordinals within that visible range. The route instructions now use the T5500 GPU1 UUID, `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, instead of relying on the reboot-sensitive numeric index `1`.

Primary references: [CUDA device enumeration and `CUDA_VISIBLE_DEVICES`](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) and [CUDA Driver API `cuDeviceGet`](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__DEVICE.html).

## Validation

All GPU work held `/home/mkinney/LLM/.gpu.lock` exclusively and set `CUDA_VISIBLE_DEVICES` to the GPU1 UUID. A Driver API module check reported visible device 0 as CC7.0 at PCI `0000:04:00.0`. Q8 matvec, ternary DP4A matvec, and three-token ternary batched matmul matched their independent CPU oracles. The production `asm-llm-gpu-volta` binary then loaded the pinned Qwen3-0.6B Q8_0 model and generated expected token `70293` for the fixed 22-token prompt.

| Observation | Result |
|---|---:|
| GPU1 UUID / PCI | `GPU-027a17b6-6c89-5218-6011-b90f4980362d` / `0000:04:00.0` |
| Volta PTX SHA-256 | `093cf5ba5f83e66fd26489fef214f034679ff4be17d308eae2d53fab121a6397` |
| Production binary SHA-256 | `3550c15dea4eec734bfd8ed9a2f77d17b01ee71d8aff48465c2cf3e5e1a271c0` |
| Model SHA-256 | `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8` |
| Q8 matvec max absolute / relative error | `1.1097636e-06` / `7.6224842e-07` |
| Ternary matvec and 3-token matmul max absolute error | `0.00012207031` for each |
| Model output | expected and actual first token `70293` |
| One-run 22-token prefill | `527.08 tok/s`; correctness smoke only, not a baseline |
| GPU0 before/after | `14,855 MiB`, `0%` |
| GPU1 after cooldown | `0 MiB`, `0%`, `42°C`, `25.92 W`; configured limit `150 W` |

The CPU-only Qwen4 pilot remained active during this bounded GPU smoke; no throughput comparison was attempted. GPU0 stayed invisible to the inference process and unchanged in the passive before/after inventory. No sustained or multi-GPU load ran.

Raw command outputs and machine-readable metadata: [evidence directory](evidence/2026-12-08-p2-13a-gpu-uuid-route/).

## Scope

This closes the device-pinning subtask only. P2.13 remains partial: quiet-host repeated throughput, long-context and KV variants, full-model ternary, reliability, and the RTX path remain open. It does not establish Qwen4 or Inkling support in `llm.asm`.
