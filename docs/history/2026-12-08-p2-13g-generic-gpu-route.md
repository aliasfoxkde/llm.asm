# P2.13g — Generic production GPU route guard

**Date:** 2026-12-08 UTC  
**Task:** P2.13g  
**Scope:** Ensure every production GPU variant fails closed when multiple CUDA devices are visible.

## Audit finding

P2.13f added `cuDeviceGetCount` only under `GPU_VOLTA`. The ordinary sm_80 build still selected visible ordinal 0 and relied on its CC8.0 check to reject the T5500's V100 GPU0. That was safe for the observed two-V100 inventory because the CC rejection precedes context retention, but it left the common route policy architecture-dependent and fragile if device inventory changed.

`shared/gpu.asm` now checks for exactly one visible device in all GPU builds immediately after `cuInit`. Any other count exits with an explicit instruction to set `CUDA_VISIBLE_DEVICES` to the intended UUID. This happens before ordinal selection, capability queries, primary-context retention and module loading. The existing CC7.0/CC8.0 architecture checks remain separate.

## Validation

- `make -B build/gpu/gpu.o` — normal sm_80 host assembly passed.
- `make -B gpu-volta` — Volta PTX extraction/build tests passed (5 extractor tests and 3 builder tests), and all host objects assembled. The final target stopped at the expected worker limitation: `libcuda.so.1` is absent locally.
- Relinked the current Volta production guard fixture on T5500 using the current `gpu.o`. With both GPUs visible and the shared GPU lock held, it exited 1 with `refusing ambiguous GPU route`. Before/after telemetry was identical: GPU0 14,855 MiB / 0%, GPU1 0 MiB / 0%, both at the unchanged configured 150 W cap.
- Also built the ordinary sm_80 host objects and linked the same production `gpu_init` fixture against the normal `GPU` object (without `GPU_VOLTA`) using T5500 `libcuda.so.1`. With both GPUs visible, it independently exited 1 with the same route error before GPU state changed. Exact object/fixture hashes, output and before/after telemetry are in [normal-build evidence](evidence/2026-12-08-p2-13g-generic-gpu-route/normal-build/). The worker still cannot link the full normal application locally because it lacks `libcuda.so.1`.
- Under the same lock, exposed only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`; the current Volta Q8 matvec test selected visible ordinal 0 at PCI `0000:04:00.0`, CC7.0, and passed 37 rows (`K=2048`) against its independent F64 oracle. Maximum absolute error was `1.1097636e-06`; maximum relative error was `7.6224842e-07`.
- GPU0 stayed at 14,855 MiB / 0%; GPU1 returned to 0 MiB, utilization sampled at 1% immediately after the short kernel, and the lock was free. No model benchmark or throughput claim was made.
- Raw output, before/after telemetry, status and binary/PTX hashes: [evidence directory](evidence/2026-12-08-p2-13g-generic-gpu-route/).

## Result and remaining boundary

P2.13g is complete. The T5500 production GPU routes are now fail-closed for multi-device visibility in both normal sm_80 and experimental Volta builds, and UUID-pinned GPU1 operator routing is verified. Users must still explicitly select the intended GPU by UUID. This does not complete P2.13 reliability coverage, establish a quiet-host throughput baseline, validate RTX behavior, or authorize sustained/dual-GPU tests. P0.7, P0.10 and the rest of P2.13 remain open as recorded in their checklists.
