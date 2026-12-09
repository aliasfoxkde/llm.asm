---
name: docs-maintenance
description: Use when adding, reorganizing, auditing, or updating repository documentation, task indexes, feature status, project memory, knowledge, decisions, skills, tools, or AI work history.
---

# Documentation maintenance

## Trigger
Use for documentation-only work, documentation that accompanies code changes, task lifecycle updates, context/memory cleanup, and documentation audits.

## Prerequisites
Read [AGENT.md](../../../docs/instructions/AGENT.md), [AI-WORKFLOW.md](../../../docs/instructions/AI-WORKFLOW.md), [documentation map](../../../docs/README.md), and applicable task checklist.

## Procedure
1. Inspect the existing tree, root README, `docs/README.md`, and affected folder indexes before editing.
2. Identify the authoritative owner for each fact:
   - tasks/status → `docs/tasks/`;
   - feature scope/status → `docs/FEATURES.md`;
   - source-backed analysis → `docs/research/`;
   - intended architecture/decision → `docs/planning/`;
   - durable current context → `docs/memory/`;
   - validated reusable fact → `docs/knowledge/`;
   - completed change/agent run → `docs/history/`;
   - reusable procedure → `.agents/skills/` plus `docs/skills/registry.md`;
   - tool capability and availability → `docs/tools/`.
3. Update the owning document first, then update short indexes that point to it.
4. Every documentation folder gets a concise README.md explaining purpose, contents, and update rules.
5. Keep root README brief. Move detail into a reference document before deleting or compressing existing information.
6. Keep task lists atomic with stable IDs, prerequisites, outputs, and measurable acceptance.
7. Store long reusable instructions in `docs/instructions/`. Keep handoffs short and point to canonical files.
8. Add sources and evidence classes. Mark unverified claims as assumption, hypothesis, user-provided, or unknown.
9. Update history for substantive work; never create a transcript or hidden-reasoning log.
10. Check relative links, stale references, duplicate claims, and consistency of indexes.

## Tools and fallback
Use repository grep/search, file reads, Git diff and links. Discover actual tools first. If automated link checking is unavailable, manually check all changed relative links and record that limitation.

## Outputs
Updated authoritative docs and folder indexes; task/status consistency; history entry for substantial reorganization.

## Verification
- All new folders have an index README.md.
- All links resolve to existing files/anchors where checked.
- No duplicate authoritative task tracker exists.
- Feature statuses match evidence.
- `git diff --check` passes.

## Safety
Do not remove technical facts or historical records without migrating them to the correct location. Do not expose secrets, private data, credentials or agent chain-of-thought.
