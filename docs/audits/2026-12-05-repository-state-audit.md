# Repository and capability audit — 2026-12-05

## Purpose and audit boundary

This is a read-only audit of the GitHub repository and documentation visible on 2026-12-05. It is not a local build/test execution report. No runtime tests were run as part of this documentation change. Statements below distinguish repository evidence, prior recorded measurements, user-provided hardware/results, and proposals.

Repository: [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm)  
Default branch snapshot inspected: `main` at `21722c5b55a20e9c4af3b636289b1982027a2d43`.  
Existing planning branch: `planning/inkling-dflash2-rtx5060ti` at `f7f3a36ceac1229f988518945e0cd0fda6d4922c`, 23 commits ahead / 0 behind main when inspected. Its draft PR is [#1](https://github.com/aliasfoxkde/llm.asm/pull/1).  
Another extant planning branch: `planning/inkling-cpu-quant-hybrid-autotune`; inspect its current diff before reuse or closure.

## Lineage and upstream policy

- This repository is a fork of [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm), which is itself based on [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm).
- The fork description identifies a handwritten PTX CUDA backend. The project retains the upstream NASM-oriented core and adds GPU inference/server work.
- The upstream `alesha-pro/llm.asm` repository had continued evolving by this audit date. Its current description advertises Qwen4-35B-A3B on RTX 3090 with SASS. This is a material architecture/feature divergence from the earlier CPU-focused upstream snapshot documented in older notes.
- Do not merge upstream wholesale or treat it as a passive source tree. First compare commit ancestry, file ownership, architecture, license, build system, and regression behavior. Cherry-pick individual improvements with explicit rationale.
- Preserve the fork's CUDA/PTX implementation and benchmark evidence. Keep upstream NASM/bare-metal/hypervisor/eBPF work distinct from GPU backend changes.

## Repository structure observed on main

The current main tree includes:
- `01-qwen3-inference/`: NASM inference engine, GPU guide and related implementation.
- `02-baremetal-os/`, `03-minigpt-train/`, `04-ring1-kernel-surgeon/`, `05-ebpf-jev/`: broader upstream project phases; not interchangeable with GPU inference runtime.
- `shared/gpu.asm`, `shared/kernels.ptx`, generated `shared/kernels_t2.ptx.inc`: CUDA driver / PTX integration and kernels.
- `scripts/server.py`: OpenAI-compatible server and engine process integration.
- `scripts/export_weights.py`, `scripts/gguf_q2_to_asmbin.py`, `scripts/merge_safetensors.py`: model export/conversion utilities. The Q2 converter is a specialized ternary workflow, not a general GGUF quantization importer.
- `scripts/test_ptx.py`, `test_arch.py`, `regress.py`, `test_server_responses.py`, `test_snapshot.py`, `fuzz_asmbin.py`, KL/PPL tools: useful validation foundation.
- `docs/ROADMAP.md`, `docs/PRACTICES.md`, research notes: current planning/evidence ledger.

The existing planning branch adds `AGENTS.md`, `docs/README.md`, Inkling/DFlash2 research and plan, Parallel Chat research and plan, and expanded roadmap tasks R16–R37. This new program plan builds on that branch rather than duplicating or discarding it.

## Capability matrix

| Area | Evidence at audit | Status |
|---|---|---|
| CPU inference | Qwen3-0.6B / dense Qwen3-Llama-style constraints documented; static NASM engine | Implemented for documented subset |
| CUDA/PTX inference | Handwritten PTX, CUDA Driver API, GPU execution for Ternary-Bonsai-1.7B path | Implemented for documented subset |
| GPU sampling | GPU temperature/top-p path and bit-exact parity recorded in commit history | Implemented; retain exactness tests |
| GPU KV | FP32, FP16, int8 variants documented | Implemented |
| GPU tensor-core prefill | MMA/GLU and attention paths documented | Implemented for current supported architecture |
| OpenAI-compatible server | Chat Completions and Responses, streaming/tools/session handling documented | Implemented for current engine |
| KV snapshots | SAVE/LOAD with model hash, dimensions, format and checksum validation | Implemented; server/session lifecycle follow-up remains |
| General GGUF | Existing ternary Q2/PQ2 converter only | Not implemented |
| Arbitrary quant types | Q2_K, IQ3_XXS, UD formats, GSQ-RCO type inventory not demonstrated | Not implemented |
| Qwen4-35B-A3B | No current runtime support demonstrated | Research target |
| Qwen4 native Engram | No current runtime support demonstrated | Research target |
| LFM2.5-24B-A2B | No current runtime support demonstrated | Research target |
| Inkling-2-Mini | Planned in existing branch; no runtime implementation proven | Research target |
| DFlash2 / DSpark | Existing roadmap/research; no native implementation proven by this audit | Research target |
| Cooperative single-request work graph | Architecture proposal only | Not implemented |
| Multi-session continuous batching | Server has engine pool; full batching semantics not proven | Audit required |
| VIVERE knowledge extraction integration | External project; no integrated artifact contract proven | Research/integration target |
| ARM64 / Android / NPU | No native runtime implementation demonstrated | Future research |

## Recorded benchmark evidence and limitations

The root README and GPU guide record Ternary-Bonsai-1.7B results on an **RTX 5060 Laptop GPU, 8 GB, sm_120, WSL2**, comparing against a named llama.cpp fork/build. The repository roadmap records the 2026-12-01 GPU sampler change, including sampled decode improvements and parity checks.

These are valid repository results for that stated system and model. They are not:
- measurements on the user's RTX 5060 Ti 16 GB Fedora workstation;
- measurements for Qwen4, LFM2.5, Inkling or other unimplemented architectures;
- evidence of general GGUF support;
- evidence of cross-device or multi-machine scaling.

The user separately reported llm.asm/Basalt throughput on the RTX 5060 Ti in prior discussions. Keep those user-run measurements in a separate provenance ledger until exact model revision, harness, build, settings, and raw output are attached. Do not combine them with ryasrk's 8 GB laptop measurements or with the separate llama.cpp fork's V100/H100/H200 numbers.

## Existing roadmap status to preserve

The current planning branch retains R1–R15 and adds R16–R37:
- R1–R2: agent-aware KV and Responses API work; snapshots and Responses API are recorded as implemented, with remaining R1 server/session work.
- R3–R9: KV compression, context extension, long-context validation, RLM, speculation and GPU grammar are proposals.
- R10: Temper kernel-search harness is in progress; promotion gates and prior kernel results are recorded.
- R16–R22: RTX 5060 Ti baseline, Inkling validation, GGUF ingestion, Inkling executor, DFlash2, memory optimization and optional tinygrad research.
- R23–R37: telemetry, serving admission, safe context efficiency, adaptive speculation, advanced verification, VIVERE capture, adapters, router, LoRA/speculator training, cooperative work graph, worker autotuning and OMP packaging.

Do not silently mark a task done based on a document or a model card. Preserve existing IDs and statuses; add new program IDs in the new task register.

## Audit findings / gaps

1. **The repository is ahead of its older docs in some areas.** Recent commits add GPU sampling, server fixes, and kernel improvements. Keep README, GPU guide, roadmap and evidence synchronized.
2. **The model loader is not yet a general model platform.** Separate architecture parsing, tensor format decoding, model execution, tokenizer/template and artifact metadata.
3. **The current GGUF path is narrow.** General GGUF parsing must not be conflated with support for every tensor quantization or model architecture.
4. **Model-specific state is a major design concern.** Inkling loop state, Qwen4 Gated DeltaNet/QSA and Engram, and LFM short-convolution/GQA state need distinct architecture adapters.
5. **Engram is not a generic key-value memory.** Qwen's learned hash-indexed representation needs model-compatible training/transfer; VIVERE claims cannot be copied directly into rows.
6. **Mobile feasibility is not determined by active parameters.** Total weight storage, expert access, physical RAM, KV/state, NPU support, bandwidth, storage latency and thermals must all be measured.
7. **Benchmark discipline is a strength worth retaining.** Existing exactness/KL/PPL/regression gates and single-GPU-job practice should remain mandatory.
8. **Reference implementations are research oracles, not dependencies by default.** Use llama.cpp, vLLM, SGLang, MLC, ExecuTorch, FlashInfer, FlashAttention, CUTLASS and tinygrad selectively.
9. **Cross-machine model parallelism should be late-stage.** Start with independent request distribution, then same-node multi-GPU, then cross-node only with measured communication benefit.
10. **Documentation branch consolidation is needed.** This branch inherits PR #1's Inkling and Parallel Chat planning. Review PR #1 after this broader roadmap is accepted; avoid parallel, competing roadmap sources.

## Immediate next steps

1. Review this branch's document set and PR diff.
2. Have the agent reproduce the audit's current-code map and run a no-change baseline on the user's hardware.
3. Close evidence gaps in the capability matrix before selecting the first runtime implementation.
4. Begin with model/architecture inventory and reproducible baselines, not a broad runtime rewrite.
