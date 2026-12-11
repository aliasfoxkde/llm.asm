# AI work record — P0.19b integrity refresh

- **Date:** 2026-12-08 15:31 UTC.
- **Task:** P0.19b.2 live progress/integrity audit; no scoring.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`; starting HEAD `796e998`.
- **Agent/client:** Codex API session; exact model version unavailable.
- **Skills:** repository `benchmarking`, `hardware-inventory`, and `docs-maintenance` were read and applied in this turn.
- **Tools:** SSH/SCP to numeric T5500 IP `192.168.0.203`; Python pinned auditor `/tmp/p0_19b_live_integrity_audit.py`; `ps`, `taskset`, `nvidia-smi`, `sha256sum`, and read-only `/proc` inspection. The auditor loads the pinned runner and dataset, validates each saved row, hashes the response file and explicitly leaves `scored=false` and `aggregate=null`.
- **Result:** Qwen4 base 100/100, Qwen4+Pi-Agent v2 100/100 and Inkling IQ3_S 50/100; all 250 observed rows passed integrity. Pilot/server remained alive, CPU-only on CPUs 0–5. GPU0 stayed user-owned at 14,855 MiB / 0%; GPU1 stayed idle. No performance run or score was performed.
- **Files:** [live report](2026-12-08-p0-19b-live-integrity-1531.md), raw auditor JSON and runtime capture under `evidence/2026-12-08-p0-19b-live-integrity-1531/`; phase 0 checklist, task index, feature status, memory and history index refreshed.
- **Validation:** the remote auditor exited successfully and verified runner/dataset hashes; all observed integrity checks passed. Documentation validation is run after edits.
- **Limitations:** pilot remains active; the unresolved shorter-prefix discrepancy remains open. No quality aggregate is available until all arms finish and the final stable files pass integrity validation.
