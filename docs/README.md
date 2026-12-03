# llm.asm documentation

This directory separates measured implementation facts, research, and proposed work.

## Start here

- [Engineering practices](PRACTICES.md)
- [Current roadmap](ROADMAP.md)
- [CPU quantization and hybrid inference research](research/2026-12-03-cpu-quant-hybrid.md)
- [Inkling CPU/GPU execution and autotuning plan](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Benchmark protocol and result schema](benchmarks/README.md)

## Related Inkling planning

The earlier [RTX 5060 Ti / Inkling / DFlash2 planning branch](https://github.com/aliasfoxkde/llm.asm/tree/planning/inkling-dflash2-rtx5060ti/docs) contains complementary model-specific research and the original DFlash2 implementation handoff. It is intentionally retained as a separate branch; this branch adds CPU quantization, hybrid execution, and autotuning rather than silently replacing that work.

## Status discipline

A proposal is not a capability. Do not describe a model, quantization type, adapter, speculative decoder, or CPU/GPU execution mode as supported until its implementation and acceptance tests pass. Record measured results with hardware, software, model hashes, exact commands, warm-up policy, and raw outputs. Keep model weights, generated binaries, credentials, and private data out of Git.
