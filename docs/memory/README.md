# Project memory

This folder contains compact, durable context that helps humans and agents resume work without rereading chat history.

## Memory layers

- [Current state](current-state.md) — authoritative snapshot of active branch, project direction, hardware targets, status and immediate next action.
- Future topic-specific memory files should be added only when they contain stable, reusable facts not better owned by a feature, research note, task or history entry.

## Rules

- Memory is a curated index, not a transcript, scratchpad or duplicate documentation store.
- Separate verified facts, user-provided facts, assumptions and unknowns. Cite the source or commit for verified claims and record verification date.
- Keep volatile facts in current-state.md and refresh them when branches, hardware, model artifacts or task priorities change.
- Do not store secrets, credentials, account identifiers, unrelated personal information, or sensitive user data.
- If information becomes stale, mark it superseded and link the replacement instead of silently rewriting history.
