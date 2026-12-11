# AI-assisted work record template

Copy this file to a dated entry under docs/history/ for a substantive session or milestone. Keep one coherent change per record.

## Required fields

- **Date/time:**
- **Task IDs:**
- **Repository / branch:**
- **Start commit:**
- **End commit:**
- **Agent/runtime:** name/version if known; otherwise unknown.
- **Skills:** skills actually read/used, paths and version/commit if known; otherwise none/unknown.
- **Tools:** exact commands, APIs or actions actually invoked.
- **Scope:** bounded objective.
- **Files/artifacts:** paths and artifact links.
- **Tests:** commands, exit status and result.
- **Measurements:** manifest/log/report links, or not applicable.
- **Decisions:** decision IDs and concise rationale.
- **Evidence class:** source-verified, runtime-observed, test-verified, measured, user-provided, assumption or hypothesis.
- **Limitations/blockers:** what was not tested or remains blocked.
- **Next task:** one stable task ID.

## Rules

- Record observable actions and results only. Do not record hidden chain-of-thought or private deliberation.
- "Skill available" is not "skill used"; "tool listed" is not "tool invoked".
- Do not infer an agent model/version, command exit status or test result. Use unknown/not run where necessary.
- Keep raw logs in a suitable artifact store and link them; avoid committing bulky or sensitive outputs.
