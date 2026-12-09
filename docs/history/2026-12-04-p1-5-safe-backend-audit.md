# P1.5a — Audit the complete safe-backend boundary

- **Date/time:** 2026-12-04 (UTC time not captured)
- **Task IDs:** P1.5a (audit only); P1.5 remains blocked
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `ef62c2486ec65cd96d1954276919a89a6c89b2bd`
- **End commit:** `c5c02e8d46bcc3416f8875ec4f8484e252737ac1`
- **Agent/runtime:** Codex; shell host `SWARMONE`, Debian 13 x86_64, AMD Ryzen 7 5700U
- **Skills:** `task-execution`, `hardware-inventory`, `benchmarking`, and `docs-maintenance`; repository files were read from `.agents/skills/`.
- **Tools:** `rg` source/call-site scans; `command -v qemu-x86_64`, `command -v qemu-system-x86_64`, `nasm -v`, and `ld --version`.
- **Scope:** Map the full CPU inference call path and identify the minimum implementation and test boundary for safe X5675 Q8 inference.
- **Files/artifacts:** [source audit evidence](evidence/2026-12-04-p1-5-safe-backend-audit.txt), `docs/tasks/phase-1-cpu-dispatch-quantization.md`, `docs/TASKS.md`, `docs/memory/current-state.md`, and `docs/history/README.md`.
- **Tests:** Source inventory only; no code changes or inference tests. NASM 2.16.03 and GNU ld 2.44 are present. QEMU user/system emulators are absent.
- **Measurements:** Not applicable; no benchmark or model execution was run.
- **Decisions:** `FAST_Q8=0` is not an X5675 fallback. The full binary must replace/gate AVX/VEX operations in math, matmul, transformer, main, serving and syscall formatting paths. Q8 FP16 scales need software conversion or an otherwise baseline-safe implementation.
- **Evidence class:** Source-verified and runtime-observed tool availability.
- **Limitations/blockers:** The current process host is not the Fedora or T5500 target. No full safe backend exists; no X5675 execution was attempted. No Westmere emulator is installed.
- **Next task:** P1.5b — implement baseline-safe scalar math primitives with deterministic parity tests.
