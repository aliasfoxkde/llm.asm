# P2.13f — fail closed on ambiguous Volta routing

**Date:** 2026-12-08 UTC  
**Starting commit:** `ce6798b`  
**Scope:** Prevent an unfiltered Volta launch on the dual-V100 T5500 from selecting physical GPU0.

## Finding and change

The Make targets already set `CUDA_VISIBLE_DEVICES` to the GPU1 UUID, but the production binary itself selected CUDA ordinal 0 without checking how many devices were visible. A manual launch with no device filter could therefore select the hosted GPU0. `GPU_VOLTA` builds now query `cuDeviceGetCount` immediately after `cuInit` and exit with an explicit route error unless exactly one device is visible. This happens before `cuDeviceGet`, primary-context retention, PTX loading, or allocation. The normal CC8+ binary is unchanged.

The assembly fixture [test_volta_route_guard.asm](../../01-qwen3-inference/test_volta_route_guard.asm) initializes only shape metadata and calls production `gpu_init`. It is intended for a dual-device host with `CUDA_VISIBLE_DEVICES` unset; the guard exits before any GPU context is created.

## Validation and result

- Fresh Volta PTX extractor/builder tests: 5 + 3 passed.
- Fresh `make -B gpu-volta`: all NASM objects and PTX built; local final link stopped at the expected missing local `libcuda.so.1` check. The same fresh objects linked on T5500 against `/lib/x86_64-linux-gnu/libcuda.so.1`.
- With both T5500 GPUs visible, the production `gpu_init` fixture exited 1 and printed `refusing ambiguous GPU route`; no context or module was loaded.
- Under the exclusive `/home/mkinney/LLM/.gpu.lock` with only `GPU-027a17b6-6c89-5218-6011-b90f4980362d` visible, the fresh Volta Q8 matvec test selected PCI `0000:04:00.0` (GPU1) and matched its independent F64 reference: 37 rows, K=2048, maximum absolute error `1.1097636e-06`, maximum relative error `7.6224842e-07`.
- Afterward GPU0 remained at 14,855 MiB / 0% utilization; GPU1 returned to 0 MiB / 0%. Both reported the unchanged 150 W configured limit. GPU1 was 42–43°C in the sampled checks. The lock was free after the test.
- This is a route safety and operator correctness check, not a model inference run or throughput baseline. The current T5500 no longer has the previously used Qwen3 `.asmbin` fixture in the searched model directories. Qwen4/Inkling remain unsupported by this runtime.

Machine-readable result and exact observed outputs: [evidence directory](evidence/2026-12-08-p2-13f-volta-route-guard/).

## Remaining GPU gates

The guard closes the unfiltered dual-device route hazard for the Volta binary. It does not establish a fresh end-to-end model baseline, quiet-host throughput, full ternary support, RTX support, Qwen4/Inkling execution, or P0.7 physical clearance for sustained/dual-GPU testing.
