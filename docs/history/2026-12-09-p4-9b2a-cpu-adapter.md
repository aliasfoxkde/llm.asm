# P4.9b.2a — Capability-gated bounded CPU calibration adapter

- **Date/time:** 2026-12-09 UTC
- **Task IDs:** P4.9b.2a code/test complete; P4.9b.2b actual T5500 run and P4.9b.3 GPU integration remain open
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `1aad222`
- **End commit:** `96a3a79` (CPU calibration adapter and task-state milestone; pushed to `origin`)
- **Agent/runtime:** Codex CLI; exact model/runtime version unknown
- **Skills:** repository `task-execution`, `docs-maintenance`, `hardware-inventory`, shared `api-and-interface-design`, cached Matt Pocock `tdd` were read/applied. The runner callback seam was accepted by the user.
- **Tools:** Python 3, `make`, Ruff, mypy, Git, SSH to `192.168.0.203` for read-only host-state checks. No T5500 workload was launched in this adapter task.
- **Scope:** bind deterministic bounded search to the existing Qwen3 CPU calibration path with model/config capability preflight, parity gating, bounded timeout, raw logs, and machine-readable search output.
- **Files/artifacts:** `scripts/bounded_cpu_calibration.py`, `scripts/test_bounded_cpu_calibration.py`, runner timing update, `test-bounded-search` target, and P4.9 task/planning updates.
- **Tests:** `make test-bounded-search` passed (11 planner, 4 runner, 1 integration test); `make test-first-run-calibration` passed (8 calibration and 7 live-check tests); Ruff lint/format, mypy, docs checks, and `git diff --check` passed.
- **Measurements:** no benchmark yet. A passive T5500 snapshot at 2026-12-09 02:08 UTC found the existing hosted GPU0 llama-server PID 1164 resident at 14,889 MiB (sampled 0% utilization), GPU1 at 0 MiB, system load 0.00/0.00/0.01 and about 88.9 GB available RAM. GPU0 remains untouched; a fresh snapshot is required immediately before the CPU run.
- **Decisions:** only Qwen3 CPU candidates are accepted by this adapter. Each candidate must pass existing config/model fingerprint validation and not exceed the hardware fingerprint's logical processor count. Every probe hides CUDA, uses the existing timeout/logging helper, and is valid only when generated tokens match the first successful candidate. Preflight duration counts against the same wall-time search budget.
- **Evidence class:** test-verified; T5500 process/resource state runtime-observed but not a benchmark.
- **Limitations/blockers:** the adapter is not yet exercised on a real model/runtime; it does not launch GPU candidates, build profiles, or handle Qwen4/Inkling, which remain unsupported by the current runtime.
- **Next task:** P4.9b.2b — run the bounded Qwen3 CPU search on the T5500 and archive raw measurements.
