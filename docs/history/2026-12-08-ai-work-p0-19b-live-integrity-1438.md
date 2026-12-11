# AI work record — P0.19b live integrity refresh, 14:38 UTC

- **Task:** Refresh integrity and resource evidence for the active P0.19b CPU pilot. No scoring or process intervention.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Skills used:** `docs-maintenance`, `hardware-inventory`, `benchmarking`.
- **Tools:** SSH to T5500 numeric IP `192.168.0.203`, pinned remote integrity auditor, `ps`, `taskset`, `nvidia-smi`, `scp`, Git and documentation checks.
- **Result:** 100/100 Qwen4 base, 100/100 Qwen4+Pi-Agent, 35/100 Inkling responses; all 235 observed rows pass integrity. Exact pinned runner and dataset hashes remain unchanged. No score or aggregate emitted.
- **Resource note:** runner PID 442520 and Inkling server PID 530831 remain live on CPUs 0–5. The server child sampled 598% CPU and 15,966,992 KiB RSS. No competing CPU benchmark was launched. GPU0 remained untouched; GPU1 was idle.
- **Evidence:** [integrity report](2026-12-08-p0-19b-live-integrity-1438.md), [auditor JSON](evidence/2026-12-08-p0-19b-live-audit-1438.json), [resource capture](evidence/2026-12-08-p0-19b-live-resources-1438.txt).
