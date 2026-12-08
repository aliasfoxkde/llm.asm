# AI work record — P0.19b audit snapshot discrepancy

- **Task:** Investigate an integrity audit that briefly returned a shorter Inkling response prefix.
- **Skills:** `codebase-review`, `benchmarking`, `docs-maintenance`.
- **Tools:** SSH, pinned auditor, response-file hashing/counting, runner-source inspection, `/proc`, `lsof`, Git.
- **Finding:** One 37-row hash matched the current file's first 37 lines; repeated full-file audits passed at 45 and 46 rows. The original runner remained live and was the only writer at follow-up. Cause of the transient observation remains unknown.
- **Disposition:** No process/data intervention, no scoring. Preserve full response output and require stable full-file validation before aggregate scoring.
- **Evidence:** [investigation report](2026-12-08-p0-19b-audit-snapshot-discrepancy.md), [latest audit](evidence/2026-12-08-p0-19b-live-audit-151624Z.json).
