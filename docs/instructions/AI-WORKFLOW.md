# AI workflow, skills, tools and evidence

This document defines how AI-assisted engineering work is managed and audited in this repository. It intentionally captures work products and evidence rather than conversation transcripts or hidden reasoning.

## 1. Work intake

Before implementation:
1. Resolve the user request to one or more IDs in `docs/tasks/`.
2. Read the task's prerequisites, acceptance criteria and referenced documents.
3. Check the branch, repository status and existing work.
4. Identify the smallest next atomic task; do not open several unrelated workstreams.
5. Identify the skills and tools needed and discover whether they are actually available.
6. Create/update a short execution note only when the task spans multiple files or has material uncertainty.

If the request is broad, first perform a bounded inventory and propose a traceable task breakdown. Do not ask the user to repeat context already captured in the repository.

## 2. Skill lifecycle

1. Discover skills available in the active client and repository.
2. Read the full skill file before using it.
3. Confirm triggers match the active task and skill prerequisites.
4. Record actual skill use in the work log, including path and version/commit when known.
5. If a repeated workflow has stable steps and acceptance checks, propose a reusable repo skill.
6. Add/update `.agents/skills/<skill-name>/SKILL.md`, validate its structure and register it in `docs/skills/registry.md`.
7. Review skill references when task files, commands, tests or APIs change.

Do not create a skill for one-off instructions or use a skill as an excuse to skip reading the task-specific technical context.

## 3. Tool lifecycle

1. Discover available tools and exact interfaces before invoking them.
2. Check authentication/authorization and whether the operation is read-only or mutating.
3. Prefer deterministic commands/APIs with explicit arguments and structured outputs.
4. For hardware commands, target the named host and capture actual outputs. Never assume local shell means the right machine.
5. Do not perform privileged, destructive, irreversible, firmware, power or physical-hardware changes without explicit approval.
6. Record meaningful calls and outcomes: tool/action, version, host, arguments or command, timestamp, exit status and artifact path.
7. Verify all writes by reading the resulting file, checking commit/PR state or running the corresponding test.

The tool inventory in `docs/tools/inventory.md` is a candidate baseline. Update it when actual availability or versions are confirmed. Do not treat a documented command as installed.

## 4. Evidence classes

Label evidence as one of:

- **Source-verified:** directly supported by a primary source, pinned revision or vendor specification.
- **Runtime-observed:** collected from the actual target machine/software; include command and date.
- **Test-verified:** pass/fail result from a reproducible test; include command, version and artifact.
- **Measured:** benchmark/profiler result; include manifest, repetitions, spread and raw log.
- **User-provided:** explicitly supplied by the user but not independently checked.
- **Assumption:** used temporarily; identify a test to resolve it.
- **Hypothesis:** plausible design or expected benefit, not yet demonstrated.
- **Unknown:** requires investigation.

Never silently upgrade user-provided facts, assumptions or hypotheses into runtime observations.

## 5. Work records

Use `docs/history/work-log-template.md` for substantial runs. One record should cover one coherent session or milestone. Include:
- date/time and repository commit before/after;
- task IDs and objective;
- agent/runtime/model only if known;
- skills actually read/used;
- tools actually invoked;
- changes and artifacts;
- tests/benchmarks and exit results;
- decisions and evidence class;
- follow-up task IDs and blockers.

A raw shell transcript is not a work record. Link raw logs separately and keep them out of Git when they contain machine paths, private data, bulky data or sensitive outputs.

## 6. Context and memory management

Use each information store for one purpose:
- **Instructions:** enduring rules and operating procedure.
- **Tasks:** current actionable work, status and acceptance.
- **Research:** source-backed analysis and unresolved hypotheses.
- **Planning:** intended architecture, alternatives and decisions.
- **Memory:** compact current context needed to resume.
- **Knowledge:** validated reusable facts and definitions.
- **History:** what changed, when, why at a high level, and evidence.
- **Skills:** reusable task procedures.
- **Tools:** available capability, requirements and verified usage.
- **Features:** user-visible support status and limitations.

Do not copy entire documents between folders. Link to the authoritative source. Update `memory/current-state.md` only when branch, priority, hardware, support status or other durable context changes. Use history for superseded decisions and completed milestones.

## 7. Research workflow

- Start with primary sources and pinned versions.
- Record the exact source revision, publication/update date, retrieval date and the claim it supports.
- Compare current event date with publication date where relevant; do not mistake a recent article about an old event for a recent event.
- For hardware, capture model SKU and actual system inventory; product-family naming may hide different interfaces/power variants.
- For model features, inspect exact config, tokenizer, tensor metadata and implementation. A model card alone is insufficient.
- Put research in `docs/research/`; move verified facts to `docs/knowledge/` with traceable source links.

## 8. Task and documentation synchronization

For every meaningful completion:
1. Update the atomic phase checklist and attach evidence.
2. Update `docs/TASKS.md` only when phase priority/summary changes.
3. Update `docs/ROADMAP.md` for milestone-level progress or priority changes.
4. Update `docs/FEATURES.md` only when user-facing capability status actually changes.
5. Update knowledge/memory when a reusable fact or active state changes.
6. Append a history record for substantial milestones.
7. Register new skills/tools or update their inventories when changed.

Keep indexes brief. Do not re-copy full task details into the roadmap or README.

## 9. Completion and handoff

A completion report must state:
- branch and commit(s);
- task IDs completed and still open;
- files changed;
- commands/tests and actual results;
- evidence artifact links;
- claims not validated;
- next atomic task.

A concise handoff should point to the canonical agent instructions, workflow instructions, task index, exact phase checklist and next task ID. Do not paste a second copy of the long-form project prompt into every handoff.
