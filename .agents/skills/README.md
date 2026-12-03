# Repository skills

Portable repository skills are stored one per directory as `SKILL.md`.

| Skill | Purpose |
|---|---|
| [docs-maintenance](docs-maintenance/SKILL.md) | Maintain documentation structure, tasks, memory and history |
| [hardware-inventory](hardware-inventory/SKILL.md) | Discover actual CPU, GPU, RAM, PCIe and platform facts |
| [benchmarking](benchmarking/SKILL.md) | Run controlled tests and preserve benchmark evidence |
| [task-execution](task-execution/SKILL.md) | Execute one atomic task at a time |

These skill files are authored but have not yet been validated in the user's selected agent client. Client discovery and one real invocation are tracked by [DOC.7](../../docs/tasks/documentation-ai-governance.md).

Read the [skill integration rules](../../docs/skills/README.md) and [registry](../../docs/skills/registry.md). The skill file is the execution procedure; docs remain the source of truth for project facts and task state.

A skill file does not install an agent runtime or grant permissions. A client may require explicit skill-path configuration or may not support this layout.
