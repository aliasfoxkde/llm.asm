# AI work record — P0.19b integrity refresh, 15:16 UTC

- **Task:** Revalidate live CPU pilot integrity and capture a request-level performance sample.
- **Skills:** `benchmarking`, `hardware-inventory`, `docs-maintenance`, `codebase-review`.
- **Tools:** SSH to `192.168.0.203`, pinned auditor, `ps`, `taskset`, `nvidia-smi`, response-file SHA/count, `/proc`, `lsof`, runner-source inspection, Git.
- **Result:** Qwen4 arms each 100/100, Inkling 46/100; all 246 observed rows passed. No scores computed. One transient 37-row audit prefix was investigated; repeated audits returned full 45- and 46-row files. Its cause remains unknown and is recorded as such.
- **Measurement:** Latest Inkling request: 517 prompt tokens at 1.267 tok/s and two output tokens at 1.024 tok/s; 408.995 s total; answer valid and correct. One request only.
- **Evidence:** [report](2026-12-08-p0-19b-live-integrity-1516.md), [audit JSON](evidence/2026-12-08-p0-19b-live-audit-151624Z.json), [request summary](evidence/2026-12-08-p0-19b-inkling-item-10769-summary.json), [snapshot discrepancy analysis](2026-12-08-p0-19b-audit-snapshot-discrepancy.md).
