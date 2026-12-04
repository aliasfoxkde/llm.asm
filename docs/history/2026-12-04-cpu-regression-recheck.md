# CPU dispatch and quantization regression recheck

- **Date:** 2026-12-04
- **Task IDs:** P1 regression recheck; no task status changed. P2.3 remains next and hardware-blocked.
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `ec93494`
- **End commit:** `deb17fb`
- **Agent/runtime:** Codex; exact runtime build unknown.
- **Skills:** `.agents/skills/task-execution/SKILL.md`, `.agents/skills/docs-maintenance/SKILL.md`; read and applied.
- **Tools:** Make, NASM, GNU ld, GCC, Python 3, project ISA-audit scripts.
- **Scope:** Rerun all CPU-only ISA dispatch, Q4/Q8, tensor metadata, synthetic inference and SAFE_CPU targets from the current checkout. This host is a Ryzen 7 5700U validation environment, not either benchmark target.

## Results

- `make test-cpu-features test-cpu-gate test-cpu-topology test-q4-kernel test-safe-q4-kernel test-tp-q4 test-safe-tp-q4 test-tensor-metadata test-q4-dequant test-inference-q4 test-safe-math test-safe-q8 test-safe-tp-q8 test-safe-dispatch test-inference-safe` — all targets exited successfully.
- `make test-math && python3 scripts/test_math.py build/test_math` — passed the numerical oracle checks for exp, sin/cos, RoPE frequencies, RMSNorm, SiLU and Q8 v1/v2 matmuls.
- Runtime dispatch and unsupported-CPU gate tests passed; all audited SAFE_CPU executables/objects contained no VEX/AVX instructions.
- Q4 AVX2 and scalar parity passed for six shapes and twelve row ranges; threaded one- and three-thread variants passed. Q4 dequant matched its oracle with zero error.
- Mixed, Q4-only, tied and untied synthetic inference matrices passed for optimized and SAFE_CPU builds. Existing Qwen3 target-host results remain in the P1.13/P1.14 records; this recheck does not replace those baselines or establish Inkling behavior.
- The safe-inference fixture emits binary bytes after its textual PASS line. The saved console evidence omits those bytes and retains the PASS line and overall zero exit status.

## Evidence and limitations

- [Sanitized full regression output](evidence/2026-12-04-cpu-full-regression.txt)
- [Math and SIMD numerical output](evidence/2026-12-04-math-vector-regression.txt)
- No GPU context, GPU benchmark, model-weight inference or external target-host performance test ran in this recheck.
- The live CPU-feature report describes the Ryzen 7 5700U validation host only; it is not evidence about the i5-13600K or X5675.

## Next atomic task

P2.3 — reproduce RTX Q8/ternary baselines only after the RTX is idle and the project GPU lock is available. Current passive evidence still shows 99% utilization and 15,109 MiB allocated.
