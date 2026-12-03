# llm.asm documentation

This directory separates measured implementation facts, research, proposed architecture, and executable work plans. A proposal is not a capability; use the status and acceptance rules in [PRACTICES.md](PRACTICES.md).

## Start here

- [Engineering practices](PRACTICES.md)
- [Current roadmap](ROADMAP.md)
- [CPU quantization and hybrid inference research](research/2026-12-03-cpu-quant-hybrid.md)
- [Two-system hardware and heterogeneous memory architecture](research/2026-12-03-heterogeneous-memory-residency.md)
- [Inkling CPU/GPU execution and autotuning plan](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Benchmark protocol and result schema](benchmarks/README.md)

## Target test systems

- **Fedora workstation:** Intel Core i5-13600K, GeForce RTX 5060 Ti 16GB, 32GB RAM.
- **Dell Precision T5500:** Intel Xeon X5675, 2× Tesla V100 16GB, 96GB RAM reported; verify installed memory, GPU SKU, PCIe topology, PSU, and cooling before stress tests.

The two systems are intentionally different. The Fedora system is the modern AVX2 / compute-capability 12.0 baseline. The T5500 is the legacy SSE4.2 / Volta compute-capability 7.0 and multi-GPU compatibility target. The current PTX fork documents compute capability 8.0+; V100 support is therefore a separate implementation and acceptance task, not an assumed feature.

## Repository lineage and work boundaries

The working repository descends from alesha-pro/llm.asm through ryasrk/llm.asm, which added the PTX CUDA backend. Keep the current aliasfoxkde/llm.asm remote as origin; add the original project as upstream and the PTX fork as ptx. See the [architecture note](research/2026-12-03-heterogeneous-memory-residency.md#3-repository-lineage-and-source-strategy) before changing repository lineage or porting code.

This planning branch is additive. The earlier [RTX 5060 Ti / Inkling / DFlash2 planning branch](https://github.com/aliasfoxkde/llm.asm/tree/planning/inkling-dflash2-rtx5060ti/docs) remains available as complementary model-specific research and handoff material. Do not rebase, delete, or overwrite that branch as part of this work.

## Status discipline

A proposal is not a capability. Do not describe a model, quantization type, adapter, speculative decoder, CPU ISA path, GPU compute-capability path, memory mapping strategy, or CPU/GPU execution mode as supported until its implementation and acceptance tests pass. Record measured results with hardware, software, model hashes, exact commands, warm-up policy, topology, and raw outputs. Keep model weights, generated binaries, credentials, and private data out of Git.
