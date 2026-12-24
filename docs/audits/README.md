# Repository audits

Audits record time-bounded findings, evidence, limitations and remediation priorities. They do not replace live task checklists or the feature matrix.

## Audits

- [2026-11-29 VIVERE research caveats for llm.asm](2026-11-29-vivere-audit-summary.md) — research caveats and limitations for the VIVERE/Engram direction.
- [2026-12-05 repository and capability audit](2026-12-05-repository-state-audit.md) — repository state and capability audit snapshot.
- [2026-12-07 implementation and code-quality audit](2026-12-07-implementation-quality-audit.md) — branch health, runtime integration boundary, build/test maintainability, CPU/GPU readiness and prioritized remediation.
- [Session audit reports archive](session-reports/) — 20 historical session-level audit snapshots from 2026-12-09 through 2026-12-14 (branch `audit/comprehensive-quality-improvement-2026-12`); preserved as historical records, not current status.

## Rules

- Record the exact repository branch and commit used for the audit.
- Separate static source observations, repository-recorded test results and independently rerun tests.
- Treat task checklists and capability matrices as authoritative for current implementation status.
- Revalidate findings against the live branch before acting; code and task state can advance during an audit.
- Map every material finding to an atomic task, accepted risk or documented non-goal.
- Preserve old audits as historical snapshots. Add a newer audit rather than silently rewriting history.
