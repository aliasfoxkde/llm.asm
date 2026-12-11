# AI work record — P0.19b live integrity, 15:12 UTC

- **Task:** Recheck pilot integrity and preserve the first request-level throughput observation without scoring partial arms.
- **Skills:** `docs-maintenance`, `hardware-inventory`, `benchmarking`, `codebase-review` (audited the temporary prefix observation).
- **Tools:** SSH to numeric T5500 IP, pinned auditor, `ps`, `nvidia-smi`, `scp`, local JSON summarization, Git and docs checks.
- **Result:** Qwen4 arms 100/100 each, Inkling 45/100; all 245 rows valid. One 15:11 audit returned a 37-row prefix hash; follow-up audits at 15:12 and 15:16 returned intact 45- and 46-row files. The same runner remained live with one open writer and no second writer was found at inspection time; the transient discrepancy cause remains unknown. No scoring was performed.
- **Measurement:** Latest completed Inkling request took 180.724 s (233-token prefill at 1.296 tok/s; two-token decode at 1.038 tok/s). It was valid but incorrect; one observation only.
- **Evidence:** [report](2026-12-08-p0-19b-live-integrity-1512.md), [audit JSON](evidence/2026-12-08-p0-19b-live-audit-151234Z.json), [request summary](evidence/2026-12-08-p0-19b-inkling-item-4638-summary.json).
