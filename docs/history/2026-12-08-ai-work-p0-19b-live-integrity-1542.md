# AI work record — P0.19b integrity refresh

- **Date:** 2026-12-08 15:42 UTC.
- **Task:** P0.19b.2 live progress/integrity audit; no scoring.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`; starting HEAD `662cff7`.
- **Agent/client:** Codex API session; exact model version unavailable.
- **Skills:** repository `benchmarking`, `hardware-inventory`, and `docs-maintenance` procedures used.
- **Tools:** SSH/SCP to T5500 numeric IP `192.168.0.203`; pinned read-only auditor `/tmp/p0_19b_live_integrity_audit.py`; `ps`, `taskset`, `nvidia-smi`, and `sha256sum`.
- **Result:** Qwen4 base 100/100, Qwen4+Pi-Agent v2 100/100 and Inkling IQ3_S 54/100; all 254 observed rows passed integrity. Pilot/server remained active CPU-only on CPUs 0–5. GPU0 remained user-owned; GPU1 remained idle. No aggregate or score was computed.
- **Files:** [live report](2026-12-08-p0-19b-live-integrity-1542.md), raw auditor JSON and runtime capture in `evidence/2026-12-08-p0-19b-live-integrity-1542/`, plus task/support/memory indexes.
- **Validation:** remote auditor verified runner and dataset hashes; all observed row checks passed and evidence files are SHA-256 recorded.
- **Limitations:** pilot remains incomplete and the prior shorter-prefix discrepancy remains unexplained. Do not score until all arms finish and final stable outputs pass integrity.
