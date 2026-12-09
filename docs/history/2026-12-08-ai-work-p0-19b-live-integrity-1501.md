# AI work record — P0.19b live integrity refresh, 15:01 UTC

- **Task:** Check live pilot integrity and resources without changing the run or scoring partial arms.
- **Skills:** `docs-maintenance`, `hardware-inventory`, `benchmarking`.
- **Tools:** SSH to T5500 numeric IP `192.168.0.203`, pinned auditor, `ps`, `taskset`, `nvidia-smi`, Git and docs checks.
- **Result:** Qwen4 base and adapter each 100/100; Inkling 42/100; all 242 observed rows valid. No score/aggregate was computed.
- **Resources:** Runner/server remained alive with server bound to CPUs 0–5 and GPU layers disabled. GPU0 remained untouched; GPU1 idle.
- **Evidence:** [report](2026-12-08-p0-19b-live-integrity-1501.md), [auditor JSON](evidence/2026-12-08-p0-19b-live-audit-150124Z.json), [resource capture](evidence/2026-12-08-p0-19b-live-resources-150124Z.txt).
