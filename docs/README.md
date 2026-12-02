# llm.asm documentation

This fork extends the original low-level x86-64 assembly project with a separate NVIDIA CUDA/PTX inference backend. Current supported models and measured performance are kept separate from proposals.

## Start here

- [Root README](../README.md) — overview and GPU quick start.
- [GPU backend guide](../01-qwen3-inference/GPU.md) — current build, model and server support.
- [Engineering practices](PRACTICES.md) — correctness, benchmarking, kernel and Git rules.
- [Roadmap](ROADMAP.md) — tasks, status and progress log.

## Planning

- [RTX 5060 Ti / GGUF / Inkling-2-Mini / DFlash2 implementation plan](planning/2026-12-02-inkling-dflash2-rtx5060ti.md) — staged engineering handoff and acceptance criteria.

## Research

- [Inkling-2-Mini, GGUF and DFlash2](research/2026-12-02-inkling-dflash2.md) — architecture, quant options, draft model and tinygrad assessment.
- [LLM / agent landscape, November 2026](research/2026-11-landscape.md) — broader inference, KV and agent research.

## Documentation policy

Keep measured capability separate from proposals. Update guides and roadmap with implementation. Record exact model revisions, hashes, hardware, commands and raw benchmark evidence. Never commit model weights, build outputs, tokens or secrets.
