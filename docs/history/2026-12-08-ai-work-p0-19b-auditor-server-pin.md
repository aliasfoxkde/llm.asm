# AI work record — P0.19b auditor server-binary pin

- **Date:** 2026-12-08
- **Objective:** make the integrity audit prove the exact upstream server executable used by the three-arm pilot.
- **Task:** P0.19b.2a.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Skills:** repository `docs-maintenance`, `task-execution`, and engineering TDD workflow.
- **Tools:** pinned protocol/source inspection; Python tests and Ruff; SCP/SSH read-only audit at `192.168.0.203`; Git.
- **Changes:** added the independent pinned llama.cpp binary SHA-256 to the auditor output and fail-closed manifest checks, plus a regression test for a changed server hash. Captured the live 69/100 Inkling integrity snapshot.
- **Validation:** 18 runner tests and 5 auditor tests pass; Ruff and format checks pass; the hardened auditor validated all 269 live rows and returned `scored=false`, `aggregate=null`.
- **Safety/limits:** read-only audit, GPU0 untouched, GPU1 idle. The full pilot remains in progress; no quality conclusion is made.
