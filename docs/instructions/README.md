# Instructions

This folder contains the canonical instructions that govern AI-agent work in this repository.

## Files

- [AGENT.md](AGENT.md) — full operating instructions, required context, execution rules and completion contract.
- [AI-WORKFLOW.md](AI-WORKFLOW.md) — how AI work, task status, research, skill use, tool calls, evidence and history are recorded.
- [handoff-template.md](handoff-template.md) — concise copy/paste prompt for a specific task ID.
- Root [AGENTS.md](../../AGENTS.md) — short discovery/bootstrap file read by compatible coding agents.

## Precedence

1. User's latest explicit instructions and safety constraints.
2. Root AGENTS.md and this canonical AGENT.md.
3. Applicable task checklist under [../tasks/](../tasks/README.md).
4. Relevant engineering practices, feature contracts and design decisions.
5. Existing implementation conventions.

When documents conflict, do not silently choose. Identify the conflicting requirement, inspect code and evidence, record a decision, and update the authoritative document. Do not create competing prompt copies.
