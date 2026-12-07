# Documentation map

This directory is the human- and agent-facing knowledge system for llm.asm. Use the index below to find the authoritative source for each kind of information. Do not duplicate large documents between folders.

## Start here

- [Task index](TASKS.md) — execution order and phase checklist links.
- [Documentation/AI governance tasks](tasks/documentation-ai-governance.md) — validate agent instruction discovery, skills, tools and documentation automation.
- [Feature matrix](FEATURES.md) — implemented, experimental, planned, blocked and unsupported capabilities.
- [Roadmap](ROADMAP.md) — milestone-level priorities and progress.
- [Engineering practices](PRACTICES.md) — correctness, testing, performance, safety and Git conventions.
- [Canonical agent instructions](instructions/AGENT.md) — full reusable operating prompt.
- [AI workflow](instructions/AI-WORKFLOW.md) — how to record AI, skills, tools and evidence.
- [Concise handoff template](instructions/handoff-template.md) — short task prompt pointing back to the canonical instructions.

## Folder map

| Folder | Purpose | Entry point |
|---|---|---|
| research/ | Source-backed analysis, technical investigations and hypotheses | [Research index](research/README.md) |
| planning/ | Intended architecture, delivery strategy and durable decisions | [Planning index](planning/README.md) |
| tasks/ | Atomic checklists, one file per implementation phase; authoritative task state | [Task files](tasks/README.md) |
| instructions/ | Long-form agent instructions, workflow and handoff policy | [Instructions index](instructions/README.md) |
| history/ | Milestones, decisions and evidence-oriented AI work records | [History index](history/README.md) |
| memory/ | Compact, curated state for resuming work across sessions | [Memory index](memory/README.md) |
| knowledge/ | Validated facts, glossary, historical baselines and primary references | [Knowledge index](knowledge/README.md) |
| skills/ | Skill authoring rules, registry and integration policy | [Skills index](skills/registry.md) |
| tools/ | Tool discovery, capability inventory and evidence requirements | [Tools index](tools/README.md) |
| benchmarks/ | Benchmark protocol and required result schema | [Benchmark protocol](benchmarks/README.md) |
| formats/ | Versioned on-disk and metadata-only format specifications | [Inkling sidecar v1 proposal](formats/inkling-sidecar-v1.md) |
| templates/ | Consistent formats for tasks, research and decisions | [Templates index](templates/README.md) |
| audits/ | Time-bounded repository, code-quality and readiness reviews | [Audit index](audits/README.md) |
| handoffs/ | Queued agent execution contracts and start gates | [Handoff index](handoffs/README.md) |

Portable repository skills are stored separately in [../.agents/skills/](../.agents/skills/README.md). The root [../AGENTS.md](../AGENTS.md) is the agent bootstrap.

## Source-of-truth rules

- Atomic task status: tasks/phase-*.md and the cross-cutting documentation governance checklist.
- Task navigation: TASKS.md.
- Feature/support status: FEATURES.md.
- Project-level milestones: ROADMAP.md.
- Engineering conventions: PRACTICES.md.
- Long reusable AI prompt: instructions/AGENT.md.
- AI-run procedure/evidence: instructions/AI-WORKFLOW.md.
- Research and hypotheses: research/.
- Time-bounded findings and remediation priorities: audits/.
- Queued agent execution contracts: handoffs/.
- Design decisions: planning/decision-log.md.
- Current durable context: memory/current-state.md.
- Validated reusable facts: knowledge/.
- Completed changes and AI work records: history/.
- Skill procedures: ../.agents/skills/*/SKILL.md; registry in skills/registry.md.
- Tool availability and interface notes: tools/.

Every folder README explains its local structure and maintenance rules. Keep indexes concise, link rather than duplicate, and distinguish verified facts from user-provided information, assumptions and hypotheses.
