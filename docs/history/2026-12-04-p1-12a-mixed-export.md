# P1.12a — Mixed Q4_0/Q8_0 v3 export metadata

- **Date:** 2026-12-04
- **Task ID:** P1.12a
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `142223d`
- **End commit:** `3134a72d31c2030767a02439db0bb39a566b4a20` (metadata and task record commit)
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution` and `docs-maintenance` repository skills applied.
- **Tools:** Python 3, NumPy, NASM, GNU ld, Make, synthetic safetensors fixtures, assembly runtime test harness.
- **Scope:** Verify v3 exporter metadata for multiple independently selected Q4_0 tensors in a mixed-precision model; retain the existing Q4 runtime rejection until inference dispatch is complete.
- **Change:** Extended the synthetic exporter test to emit Q4_0 embedding, q projection, up projection and down projection while leaving remaining projections Q8 and all normalization tensors F32. Assertions inspect every descriptor's dtype/layout, descriptor count, byte ranges and non-overlap. Existing v1/v2/v3 Q8 tests remain in the same suite.
- **Validation:** `make inference` succeeded on Fedora. `ASM_BIN=build/asm-llm python3 scripts/test_asmbin_export_metadata.py` passed (one test method; legacy v1/v2 and v3 Q8 load/run behavior plus the Q4 fail-closed path are exercised). The mixed Q4 artifact is decoded and checked by the independent descriptor reader; it is not passed to the runtime because runtime Q4 support is not implemented.
- **Evidence:** [mixed export and regression output](evidence/2026-12-04-p1-12a-mixed-export-tests.txt), [P1.12 integration plan](../planning/2026-12-04-p1-12-mixed-q4-integration.md).
- **Limitations:** This proves exporter/container metadata only. Python reference Q4 model loading and mixed inference remain unimplemented; assembly Q4 inference remains fail-closed. No performance or quality claim is made.
- **Next atomic task:** P1.12b — implement mixed Q4/Q8 tensor loading and deterministic forward parity in the independent Python reference reader.
