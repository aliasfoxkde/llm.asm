# AI work record — P0.19b live integrity refresh, 14:55 UTC

- **Task:** Preserve the active pilot's integrity/resource state without scoring or altering it.
- **Skills:** `docs-maintenance`, `hardware-inventory`, `benchmarking`.
- **Tools:** SSH to numeric T5500 IP `192.168.0.203`, pinned integrity auditor, `ps`, `taskset`, `nvidia-smi`, Git and documentation checks.
- **Result:** Qwen4 base and Qwen4+Pi-Agent v2 each 100/100; Inkling 40/100; all 240 observed rows passed integrity. No score or aggregate was produced.
- **Resources:** Runner PID 442520 and Inkling server PID 530831 stayed on CPUs 0–5. The separate one-CTA GPU1 smoke did not use pilot CPUs; GPU0 was untouched and GPU1 returned to idle.
- **Evidence:** [integrity report](2026-12-08-p0-19b-live-integrity-1455.md), [auditor JSON](evidence/2026-12-08-p0-19b-live-audit-145512Z.json), [resource capture](evidence/2026-12-08-p0-19b-live-resources-145512Z.txt), [GPU smoke report](2026-12-08-p2-7-volta-current-source-rerun.md).
