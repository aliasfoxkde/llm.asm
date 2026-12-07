# Agent handoffs

Handoff documents are explicit execution contracts for a named follow-on scope. They supplement, but never override, [AGENTS.md](../../AGENTS.md), [canonical agent instructions](../instructions/AGENT.md), [AI workflow](../instructions/AI-WORKFLOW.md) or the authoritative phase checklists.

## Active handoffs

- [Post-current-scope runtime integration and quality handoff](2026-12-07-post-current-scope-agent-handoff.md) — start only after the active owner-authorized Phase 1 scope is complete or explicitly checkpointed.

## Rules

- State the exact baseline branch/commit and revalidate it before execution.
- Include an explicit start gate, first atomic task, non-goals, validation commands/evidence and stop conditions.
- Never assume an unfinished task is complete because the handoff document exists.
- Keep one implementation task active at a time unless the phase checklist allows independent work.
- Report completed work, exact commits, test commands/results, artifacts and blockers. Do not record private reasoning.
