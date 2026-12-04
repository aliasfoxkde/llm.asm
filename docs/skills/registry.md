# Skill registry

| Skill | Path | Trigger | Status | Review |
|---|---|---|---|---|
| docs-maintenance | [SKILL.md](../../.agents/skills/docs-maintenance/SKILL.md) | Documentation organization, index, memory, task or history maintenance | Codex CLI 0.149.0 discovery confirmed; read and used 2026-12-04 | 2026-12-04 runtime check |
| hardware-inventory | [SKILL.md](../../.agents/skills/hardware-inventory/SKILL.md) | Hardware/ISA/GPU/PCIe/RAM discovery on a target system | Codex CLI 0.149.0 discovery confirmed; read and used on Fedora and T5500 2026-12-04 | 2026-12-04 runtime check |
| benchmarking | [SKILL.md](../../.agents/skills/benchmarking/SKILL.md) | Controlled performance, quality or memory benchmark | Codex CLI 0.149.0 discovery confirmed; read; no performance benchmark run because runtime gates are not met | 2026-12-04 runtime check |
| task-execution | [SKILL.md](../../.agents/skills/task-execution/SKILL.md) | Work on a phase checklist atomic task | Codex CLI 0.149.0 discovery confirmed; read and used for P0 task execution | 2026-12-04 runtime check |

Codex CLI 0.149.0 exposed the four repository skill paths in `codex debug prompt-input`; this run read the applicable files before use. The same diagnostic did not show root `AGENTS.md` as automatically injected; this run explicitly read it. This finding is specific to that client/version and diagnostic, and does not prove behavior in other clients. See DOC.6–DOC.7 in [the governance task list](../tasks/documentation-ai-governance.md).

Review status after changes to referenced task IDs, commands, test contracts or documentation architecture. A skill must be read and found applicable before it is used.
