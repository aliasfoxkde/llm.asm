# P1.12b — Mixed Q4_0/Q8_0 Python reference loading

- **Date:** 2026-12-04
- **Task ID:** P1.12b
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `3134a72`
- **End commit:** `1e9d8a5f993cfd537f5ffc8adb67fa9aa42c17d0` (Python reference and evidence commit)
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `benchmarking`, and `docs-maintenance` repository skills applied.
- **Tools:** Python 3, NumPy, `mmap`, Make-built Fedora x86-64 runtime for old-format regression, gzip/pinned baseline artifacts.
- **Scope:** Make `scripts/verify_ref.py` load v3 mixed Q4_0/Q8/F32 tensors from descriptor offsets and expose each tensor's actual precision, while retaining v1/v2 legacy Q8 loading.
- **Implementation:** The reference reader validates the complete canonical tensor inventory, identity/order/shape, supported dtype/layout, payload range before metadata and descriptor size. It reads per-tensor Q8 scales from each tensor's layout, decodes Q4 packed blocks for row lookup, and computes Q4 matvecs without materializing expanded weights. A per-tensor precision manifest identifies Q4_0, Q8_0 with FP16/FP32 scales, and F32 norms.
- **Validation:** `ASM_BIN=build/asm-llm python3 scripts/test_asmbin_export_metadata.py` passed. On a deterministic one-layer synthetic model, selected embedding/q/up/down Q4 matvecs match dense NumPy products over separately dequantized Q4 blocks (`rtol=2e-5`, `atol=2e-5`); one-token mixed-model logits match an oracle path replacing Q4 matvecs with direct dense matrix multiplication (`rtol=2e-4`, `atol=2e-4`). The same test checks per-tensor precision labels and the runtime's Q4 rejection. `python3 -m py_compile scripts/verify_ref.py scripts/test_asmbin_export_metadata.py` passed. A 128-token Qwen3-0.6B Q8 reference run matched preserved T5500 logits at top-1 8835, cosine 1.000000000, RMSE `6.9075836e-06`, max absolute error `3.2186508e-05`.
- **Evidence:** [mixed model load/oracle and legacy runtime regression](evidence/2026-12-04-p1-12b-python-mixed-load.txt), [Qwen3 Q8 reference comparison](evidence/2026-12-04-p1-12b-reference-q8-regression.txt), [P1.12 staged plan](../planning/2026-12-04-p1-12-mixed-q4-integration.md).
- **Limitations:** This updates the independent Python reference only. Assembly Q4_0 model loading/inference remains fail-closed; no runtime Q4 performance or model-quality claim is made.
- **Next atomic task:** P1.12c — add exact Q4_0 descriptor length/offset validation to the assembly loader without enabling incomplete inference dispatch.
