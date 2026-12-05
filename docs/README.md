# llm.asm documentation

This fork extends the original low-level x86-64 assembly project with a separate NVIDIA CUDA/PTX inference backend. Current supported models and measured performance are kept separate from proposals.

## Start here

- [Root README](../README.md) — overview and GPU quick start.
- [GPU backend guide](../01-qwen3-inference/GPU.md) — current build, model and server support.
- [Engineering practices](PRACTICES.md) — correctness, benchmarking, kernel and Git rules.
- [Roadmap](ROADMAP.md) — tasks, status and progress log.

## Planning

- [Parallel Chat Architecture](planning/2026-12-parallel-chat-architecture.md) — single-stream-first turnkey serving, explicit multi-session mode, context efficiency, adaptive speculation, VIVERE/LoRA and execution phases.
- [RTX 5060 Ti / GGUF / Inkling-2-Mini / DFlash2 implementation plan](planning/2026-12-02-inkling-dflash2-rtx5060ti.md) — staged model bring-up and DFlash2 implementation handoff.

## Research

- [Parallel Chat Architecture and token efficiency](research/2026-12-parallel-chat-architecture.md) — single-stream vs multi-session throughput, RTK-inspired compaction, context-aware speculation, PaPaSpec, VIVERE and LoRA.
- [Inkling-2-Mini, GGUF and DFlash2](research/2026-12-02-inkling-dflash2.md) — architecture, quant options, draft model and tinygrad assessment.
- [LLM / agent landscape, November 2026](research/2026-11-landscape.md) — broader inference, KV and agent research.

## Agent instructions

- [AGENTS.md](../AGENTS.md) — repository analysis, atomic execution, correctness gates and handoff rules.

## Documentation policy

Keep measured capability separate from proposals. Update guides and roadmap with implementation. Record exact model revisions, hashes, hardware, commands and raw benchmark evidence. Never commit model weights, build outputs, tokens or secrets.


## Consolidated platform program (2026-12-05)

- [Repository state audit](audits/2026-12-05-repository-state-audit.md) — current capability boundary, lineage, benchmark provenance and gaps.
- [Platform architecture roadmap](planning/2026-12-platform-architecture-roadmap.md) — model portfolio, architecture boundaries, Engram, mobile, multi-device and milestones.
- [Atomic task register](planning/2026-12-atomic-task-register.md) — phased, actionable tasks with prerequisites and acceptance evidence.
- [Agent handoff](planning/2026-12-agent-handoff.md) — copy/paste execution instructions for the coding agent.
- [Engram artifact and benchmark contract](planning/2026-12-engram-artifact-and-benchmark-contract.md) — manifests, compatibility, memory accounting and experiment protocol.
- [Model architecture research](research/2026-12-model-architecture-landscape.md) — Qwen4, Qwen3.8 Engram transfer, LFM2.5 and Inkling.
- [Engram and VIVERE transfer research](research/2026-12-engram-vivere-transfer.md) — knowledge extraction, distillation, capacity and residency.
- [External code references](research/2026-12-reference-projects.md) — projects, papers, inspection priorities and license checklist.
- [ARM64/mobile research](research/2026-12-mobile-arm64.md) — ARM CPU, Android, Adreno and QNN roadmap.

