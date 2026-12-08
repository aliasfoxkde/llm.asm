# DOC.6–DOC.7 — Current client instruction and skill recheck

**Captured:** 2026-12-08 UTC  
**Repository:** `aliasfoxkde/llm.asm`, branch `planning/inkling-cpu-quant-hybrid-autotune`

## Observed clients

The active Codex API session's injected skill catalog exposed all four project skills with repository-local paths under `/nas/Temp/repos/llm.asm/.agents/skills/`: `task-execution`, `benchmarking`, `hardware-inventory`, and `docs-maintenance`. Their files were read and applied to the current task. This is direct evidence of this session's catalog behavior.

The installed shell CLI reported `codex-cli 0.149.0`. `codex debug prompt-input 'Check repo-specific instructions and available skills.'` returned three visible message entries. The developer entry contained the global skill catalog; it named the four skill names but used global aliases rather than exposing those four repository-local `SKILL.md` paths. The user entry contained the root `AGENTS.md` text because that text was explicitly supplied in the user request. The diagnostic did not show the root file being read from disk or the contents of `docs/instructions/AGENT.md` and `AI-WORKFLOW.md` being injected automatically. The root AGENTS text references those long-form files, but a reference is not their content.

Accordingly, this run read `AGENTS.md`, `docs/instructions/AGENT.md`, `docs/instructions/AI-WORKFLOW.md`, `docs/README.md`, `docs/TASKS.md`, and the applicable phase/governance checklists from the working tree. Do not generalize this shell CLI diagnostic to the active API wrapper or claim that a path reference proves file loading.

## Result

- **DOC.6 remains met:** the project instructions were available from explicit user context and were verified/read from disk; no automatic root or long-form instruction injection is assumed.
- **DOC.7 remains met for this active API session:** the API skill catalog exposed the four local skills, and their files were read before use. The separate CLI prompt diagnostic did not independently prove local skill discovery.
- Prior 2026-12-04 results remain historical evidence for the CLI at that time. This recheck narrows the claim instead of overwriting that history.

The sanitized prompt diagnostic was inspected in `/tmp/llmasm-prompt-input.json`; only message roles/keys and boolean presence of distinctive instruction/skill markers were printed. No full prompt dump was committed.
