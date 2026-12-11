# Skills

This folder defines how reusable AI-agent skills are authored, versioned, discovered and audited. Executable, repository-managed skills live under [../../.agents/skills/](../../.agents/skills/README.md) in the `SKILL.md` format.

## Principles

- A skill is a reusable procedure for a recurring task, not a second project plan or a replacement for tests.
- Each skill has a narrow trigger, prerequisites, stepwise procedure, safety limits, outputs and verification criteria.
- Keep skills concise; link detailed project knowledge, task lists and benchmark protocols rather than copying them.
- Skills must not claim tools are available. They must discover the actual environment and provide a documented fallback.
- Every skill is reviewed when its referenced paths, commands, APIs or acceptance criteria change.
- Repository presence does not prove agent-client support. Client discovery and invocation must be verified separately.

## Current repository skills

| Skill | Location | Purpose |
|---|---|---|
| Repository documentation maintenance | [docs-maintenance](../../.agents/skills/docs-maintenance/SKILL.md) | Keep indexes, tasks, memory, decisions and history synchronized |
| Hardware inventory | [hardware-inventory](../../.agents/skills/hardware-inventory/SKILL.md) | Capture CPU, GPU, PCIe, RAM, driver and platform facts |
| Benchmark execution | [benchmarking](../../.agents/skills/benchmarking/SKILL.md) | Run controlled comparisons and preserve raw evidence |
| Atomic task execution | [task-execution](../../.agents/skills/task-execution/SKILL.md) | Execute one task at a time with explicit acceptance gates |

**Integration status:** the four skill files are authored and registered. Their discovery/invocation in the user's selected agent clients remains unverified and is tracked by [DOC.7](../tasks/documentation-ai-governance.md).

## Adding or changing a skill

Use [skill-authoring.md](skill-authoring.md). Record each skill's owner, revision, triggers, dependencies, tool capabilities, validation and last review in [registry.md](registry.md). Keep skill instructions portable; provider-specific adapters may reference the same canonical procedure.
