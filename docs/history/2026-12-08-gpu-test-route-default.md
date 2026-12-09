# GPU test route default correction

**Date:** 2026-12-08 UTC  
**Task:** P2.13e  
**Status:** complete for preventing generic GPU tests from exposing T5500 GPU0.

## Finding and correction

The generic `gpu-test` target held `/home/mkinney/LLM/.gpu.lock` but did not set `CUDA_VISIBLE_DEVICES`. Its test harness calls Driver API ordinal 0, so on the dual-V100 T5500 it could select the hosted GPU0. The recipe now filters to `GPU_TEST_DEVICE`, which defaults to the exact T5500 GPU1 UUID. On another compatible host, the variable can be set explicitly (for example, `GPU_TEST_DEVICE=0`).

The suite loads the normal sm_80 PTX and requires CC8.0+. The V100 is CC7.0, so it is deliberately not executed on this card; the Volta-specific targets cover only the separately validated entries. This correction protects GPU0 and does not change architecture support.

## Validation

- `make -n gpu-test` expands the locked recipe with `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d`.
- `make -n gpu-volta-module-test` independently retains the same UUID filter.
- The UUID-filtered physical module JIT check passed on T5500 GPU1 in the same route audit; GPU0 remained unchanged and GPU1 returned idle.
- No sm_80 kernel test was run on V100 because it is outside the kernel's CC8.0+ requirement.

Raw Make expansion and hardware inventory: [evidence directory](evidence/2026-12-08-gpu-test-route-default/).
