# Planning

Planning documents explain objectives, constraints, alternatives, architecture and intended delivery order. They are not the live task tracker.

## Files

- [Inkling CPU/GPU, memory and autotuning plan](2026-12-03-inkling-cpu-gpu-quant-autotune.md) — main implementation strategy and design rationale.
- [Benchmark platform, public website and cross-platform application](2026-12-09-benchmark-platform-product-plan.md) — benchmark system, public data, product site, CSR app and delivery order.
- [Deployment and cross-platform runtime architecture](2026-12-09-deployment-and-cross-platform-architecture.md) — general native host, installed WebOS, container, browser and remote boundaries.
- [CSR-first web application](2026-12-09-csr-first-web-app.md) — client architecture and inference providers.
- [Brand and marketing site](2026-12-09-brand-and-marketing-site.md) — positioning, routes and evidence-linked claims.
- [Agent handoff](2026-12-09-agent-handoff.md) — execution guidance for the P7 workstream.
- [Decision log](decision-log.md) — durable decisions, rejected alternatives, rationale and evidence.
- [P1.12 mixed Q4_0/Q8_0 integration](2026-12-04-p1-12-mixed-q4-integration.md) — staged metadata, reference-reader, runtime and dispatch gates.
- [Inkling CPU runtime boundary](2026-12-05-inkling-cpu-runtime-boundary.md) — isolated architecture boundary and staged correctness gates for future CPU implementation.
- [P3.1 memory-region contract](2026-12-08-memory-region-contract.md) — canonical backing, per-device mappings, pin state, in-flight references and retirement lifecycle.
- [P3.2 read-only file region](2026-12-08-readonly-file-region.md) — file-backed immutable host mapping, identity metadata, lifecycle integration, tests and limits.
- [P3.3 Qwen4 PLE lookup contract](../research/2026-12-08-qwen4-ple-lookup-contract.md) — pinned upstream formula, selected metadata and CPU row lookup boundary.
- [P3.4 bounded staging pool](2026-12-08-pinned-staging-pool.md) — backend-neutral pool lifecycle and bounded T5500 GPU1 registration/copy validation.
- [P3.7 asynchronous staging pipeline](2026-12-08-async-staging-pipeline.md) — queue depth, event-fenced lease lifetime, cleanup and test/runtime boundary.
- [P3.8 per-device hot-row cache](2026-12-08-hot-row-cache.md) — key/version identity, replacement policy, leased-slot lifetime and fake-backend boundary.
- [P3.10 expert residency metadata](2026-12-08-expert-residency-metadata.md) — explicit tier/state transitions, bounded leases and metadata-only boundary.
- [P3.13 cold expert staging](2026-12-08-cold-expert-staging.md) — staged host load, UUID-pinned GPU1 promotion and runtime-binding gates.

## Rules

- Keep plans at milestone/design level; put checkable atomic work in [../tasks/](../tasks/README.md).
- Keep research evidence in [../research/](../research/README.md).
- Link all task IDs to the plan sections that explain them.
- When architecture changes, update the decision log and affected task acceptance criteria.
