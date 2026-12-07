# Planning

Planning documents explain objectives, constraints, alternatives, architecture and intended delivery order. They are not the live task tracker.

## Files

- [Inkling CPU/GPU, memory and autotuning plan](2026-12-03-inkling-cpu-gpu-quant-autotune.md) — main implementation strategy and design rationale.
- [Decision log](decision-log.md) — durable decisions, rejected alternatives, rationale and evidence.
- [P1.12 mixed Q4_0/Q8_0 integration](2026-12-04-p1-12-mixed-q4-integration.md) — staged metadata, reference-reader, runtime and dispatch gates.
- [Inkling CPU runtime boundary](2026-12-05-inkling-cpu-runtime-boundary.md) — isolated architecture boundary and staged correctness gates for future CPU implementation.
- [Post-current-scope runtime integration and engineering-quality plan](2026-12-07-post-current-scope-runtime-integration-and-quality-plan.md) — queued plan to turn validated CPU operators into a complete runtime and strengthen CI/build maintainability.
- [Implementation quality audit](../audits/2026-12-07-implementation-quality-audit.md) — evidence-backed findings and remediation priorities.

## Rules

- Keep plans at milestone/design level; put checkable atomic work in [../tasks/](../tasks/README.md).
- Keep research evidence in [../research/](../research/README.md).
- Link all task IDs to the plan sections that explain them.
- When architecture changes, update the decision log and affected task acceptance criteria.
