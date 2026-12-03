---
name: task-execution
description: Use when implementing any item in the repository's phase-based atomic task lists.
---

# Atomic task execution

## Trigger
Use whenever the user or project plan asks an agent to implement a P0–P5 checklist item or a bounded engineering change.

## Prerequisites
Read [canonical agent instructions](../../../docs/instructions/AGENT.md), [AI workflow](../../../docs/instructions/AI-WORKFLOW.md), [task index](../../../docs/TASKS.md), and the exact phase task list.

## Procedure
1. Resolve the requested scope to a stable task ID.
2. Verify prerequisites and current status. If a prerequisite is missing, stop and record the blocker.
3. Inspect current branch, HEAD, dirty status, related implementation, tests and latest relevant history.
4. Select one atomic task; split it into child IDs if it cannot be implemented and verified in one coherent unit.
5. Define the expected change, tests and evidence before editing.
6. Implement only that scope; avoid unrelated refactors.
7. Add/update tests and docs with the implementation.
8. Run targeted tests, then required regression and quality gates.
9. Inspect diff, status, generated artifacts, secrets and untracked files.
10. Write an AI work record when the work is substantive.
11. Update task status only if acceptance criteria pass; update roadmap/feature/memory/knowledge only when their content changes.
12. Commit/push only when user authorization and task instructions allow; verify resulting branch state.

## Outputs
A bounded implementation diff, passing/failing test evidence, updated task state and concise handoff to the next task.

## Verification
The task's acceptance criteria must all be evidenced. Build-only success is not enough for an inference kernel, new format or scheduler.

## Stop conditions
Do not force-push, discard unknown changes, run unapproved privileged commands, claim support without tests, or continue past a physical safety blocker.
