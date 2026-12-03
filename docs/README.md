# llm.asm documentation

This directory separates measured implementation facts, research, and proposed work.

## Start here

- [Engineering practices](PRACTICES.md)
- [Current roadmap](ROADMAP.md)
- [CPU quantization and hybrid inference research](research/2026-12-03-cpu-quant-hybrid.md)
- [Inkling CPU/GPU execution and autotuning plan](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Benchmark protocol and result schema](benchmarks/README.md)

## Status discipline

A proposal is not a capability. Do not describe a model, quantization type, adapter, speculative decoder, or CPU/GPU execution mode as supported until its implementation and acceptance tests pass. Record measured results with hardware, software, model hashes, exact commands, warm-up policy, and raw outputs. Keep model weights, generated binaries, credentials, and private data out of Git.
