# Skill registry

| Skill | Path | Trigger | Status | Review |
|---|---|---|---|---|
| docs-maintenance | [SKILL.md](../../.agents/skills/docs-maintenance/SKILL.md) | Documentation organization, index, memory, task or history maintenance | Codex CLI 0.149.0 discovery confirmed; read and used 2026-12-04 | 2026-12-04 runtime check |
| hardware-inventory | [SKILL.md](../../.agents/skills/hardware-inventory/SKILL.md) | Hardware/ISA/GPU/PCIe/RAM discovery on a target system | Codex CLI 0.149.0 discovery confirmed; read and used on Fedora and T5500 2026-12-04 | 2026-12-04 runtime check |
| benchmarking | [SKILL.md](../../.agents/skills/benchmarking/SKILL.md) | Controlled performance, quality or memory benchmark | Codex CLI 0.149.0 discovery confirmed; read; no performance benchmark run because runtime gates are not met | 2026-12-04 runtime check |
| task-execution | [SKILL.md](../../.agents/skills/task-execution/SKILL.md) | Work on a phase checklist atomic task | Codex CLI 0.149.0 discovery confirmed; read and used for P0 task execution | 2026-12-04 runtime check |

The active Codex API session exposed the four repository-local skill entries and paths in its injected skill catalog; this session read the applicable files before use. The separate Codex CLI 0.149.0 `debug prompt-input` diagnostic showed the skill names via global aliases, not the local skill paths, and showed the root `AGENTS.md` text only in the caller-supplied user entry. The long-form docs were referenced, not injected. See the [current client recheck](../history/2026-12-08-doc-6-7-client-recheck.md) and DOC.6–DOC.7 in [the governance task list](../tasks/documentation-ai-governance.md).

Review status after changes to referenced task IDs, commands, test contracts or documentation architecture. A skill must be read and found applicable before it is used.
