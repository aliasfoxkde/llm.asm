# Research

This folder contains source-backed investigations, technical analysis, compatibility findings and hypotheses not yet promoted to validated knowledge.

## Current research

- [Community benchmark platforms and methodology](2026-12-09-community-benchmark-platforms.md)
- [Agentic workload and inference-efficiency benchmark papers](2026-12-09-agentic-and-energy-benchmark-papers.md)
- [Native / Direct Host performance deployment](2026-12-09-native-direct-host-performance.md)
- [Browser CSR, WebAssembly and WebGPU inference](2026-12-09-browser-csr-inference.md)
- [Bootable AI-native WebOS alignment](2026-12-09-bootable-webos-alignment.md)
- [Runtime systems, Vulkan and inference research](runtime-systems/README.md)
- [CUDA mapping of read-only host-file pages](2026-12-08-cuda-mapped-readonly-host-pages.md)
- [Mapped-host row-read benchmark: interpretation and follow-up](2026-12-08-mapped-host-read-benchmark.md)
- [Qwen4 PLE lookup contract](2026-12-08-qwen4-ple-lookup-contract.md)
- [Qwen4-35B-A3B target model and implementation readiness](2026-12-05-qwen4-model-target.md)
- [P0.19b MMLU-Pro CPU comparison protocol](2026-12-07-mmlu-pro-cpu-comparison-protocol.md)
- [GPU kernel memory and throughput strategy](2026-12-05-gpu-kernel-memory-throughput-strategy.md)
- [Volta inference subset source and compatibility audit](2026-12-08-volta-subset-implementation-audit.md)
- [CPU quantization and hybrid CPU/GPU inference](2026-12-03-cpu-quant-hybrid.md)
- [Heterogeneous memory, expert residency and two-system hardware](2026-12-03-heterogeneous-memory-residency.md)
- [ARM64, Android and low-power mobile inference](2026-12-04-arm64-android-mobile.md)
- [Pinned upstream Q4_0 format rules](2026-12-04-q4-0-upstream-format.md)
- [T5500/V100 P0.7 vendor-source recheck](2026-12-08-t5500-v100-p0-7-vendor-source-recheck.md)
- [T5500 and V100 SXM2 physical safety evidence](2026-12-04-t5500-v100-sxm2-safety.md)
- [Inkling2Loop runtime gap and acceptance contract](2026-12-04-inkling2loop-runtime-gap.md)
- [Pinned Inkling short-convolution source contract](2026-12-05-inkling-convolution-source-contract.md)
- [Inkling-2-Mini, GGUF quantization and DFlash2](2026-12-02-inkling-dflash2.md)
- [Adapter-aligned speculative decoding and hybrid draft portfolio](2026-12-adapter-aligned-speculative-decoding.md)
- [Compact latent reasoning and dynamic compute allocation](2026-12-compact-latent-reasoning.md)
- [Domain-specialized LoRA portfolios and logical routing](2026-12-domain-specialized-lora-routing.md)
- [Engram addressing, semantic retrieval and VIVERE knowledge overlays](2026-12-engram-vivere-retrieval-optimization.md)
- [Engram optimization and VIVERE knowledge-transfer research](2026-12-engram-vivere-transfer.md)
- [Joint adaptive reasoning and cooperative inference research program](2026-12-joint-reasoning-throughput-research-program.md)
- [Google LiteRT and LiteRT-LM runtime architecture review](2026-12-litert-runtime-review.md)
- [ARM64 and mobile inference research plan](2026-12-mobile-arm64.md)
- [Model architecture research: Qwen4, LFM2.5 and Inkling](2026-12-model-architecture-landscape.md)
- [Parallel chat architecture, single-stream inference and token efficiency](2026-12-parallel-chat-architecture.md)
- [Quantization research: APEX, GPTQ, RCO and low-bit methods](2026-12-quantization-apex-gptq-ternary-review.md)
- [Qwen4 CodeSec-REAP-25pct expert pruning and domain specialization](2026-12-qwen4-codesec-reap-review.md)
- [Qwen4 RCO quantization and recurrent-loop adapter review](2026-12-qwen4-rco-quantization-and-loop-adapter-review.md)
- [Recurrent-depth adaptation of Qwen4-35B-A3B](2026-12-recurrent-depth-qwen4.md)
- [External code and research references for llm.asm](2026-12-reference-projects.md)
- [Reinforcement learning and domain-adapter training research](2026-12-rl-domain-adapter-training-review.md)

## Research record standard

Each substantial note includes date, status, question, summary, confirmed facts, assumptions, implications, unresolved questions, primary references and next validation step.

Use primary sources where practical: upstream source, vendor manuals/specifications, CUDA documentation, model metadata and papers. Record exact version/commit/date. A web page does not prove local implementation support.

Move durable validated conclusions into [knowledge](../knowledge/README.md), linking back to research. Keep execution tasks in [tasks](../tasks/README.md).

- [Pinned ggml CPU state-mix arithmetic](2026-12-06-pinned-ggml-state-mix-arithmetic.md) — source-ordered scalar/SIMD dot and softmax behavior for the Inkling later-pass state mix.
