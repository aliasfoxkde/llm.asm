# Concise agent handoff template

Use this for task-specific handoffs. Keep the long-form rules in [AGENT.md](AGENT.md); do not paste a second full instruction set into every request.

---

Work in repository `aliasfoxkde/llm.asm`, branch `<branch>`.

Read root `AGENTS.md`, `docs/instructions/AGENT.md`, `docs/instructions/AI-WORKFLOW.md`, `docs/TASKS.md`, and the exact phase checklist for **<TASK-ID>**. Read only the additional research, planning, feature, tool and skill references needed for that task.

Execute **<TASK-ID> only**, splitting it into independently verifiable subtasks where necessary. Inspect the current implementation before changing it. Work deterministically from source, specifications and measurements; do not guess, repeatedly second-guess or emit reasoning traces.

Discover and use applicable skills and available tools; do not assume they are installed or authorized. Record skills actually used, tools actually invoked, commands, outputs, tests, artifacts and commit references. Update the authoritative task checklist and relevant docs/history. Do not claim completion until the acceptance criteria pass.

Preserve existing work and regression behavior. Do not perform destructive, privileged, physical-hardware, power/cooling or stress-test actions without required authorization and safety checks. Commit and push only when authorized. Report the branch, commit, changed files, tests/results, limitations and the next task.

**Start with:** <TASK-ID> — <one-line task title>.
