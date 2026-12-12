# Research assessment: phase-specialized inference, GPU transport, and model state

**Date:** 2026-12-10  
**Disposition:** Adopt design patterns; do not copy third-party source or replace the current execution architecture.

## Executive decision

| Project | Main contribution | Relevance | Recommended disposition |
|---|---|---:|---|
| [Ember Engine](https://github.com/Kryzern/ember-engine) | DFlash2/MTP, multi-token verification, prefill/decode state handoff, workspace planning, quantized/tiered KV | High | Extend R8 and memory/state contracts. Treat kernels as research references. |
| [Disaggregated Quantization](https://github.com/IST-DASLab/disaggregated-quantization) | Separate prefill/decode representations, QADD training, NVFP4 prefill, SSD-offloaded prefill weights | High | Prototype shared-weight phase specialization first. Gate a trained prefiller and ODP behind measured need. |
| [LatentPort](https://github.com/LatentPort/latentport) | Immutable snapshots, learned KV compaction, hybrid recurrent/convolution/attention state, pair-specific cross-model transfer | Very high | Primary reference for a versioned state ABI and state lifecycle. Keep compaction and model transfer model-specific. |
| [nvdriver](https://github.com/nvdriver/nvdriver) | Clean-room Linux NVIDIA kernel driver, DMA/P2P/BAR1/UVM paths, telemetry and device bring-up | Situational | External platform qualification and transport research. Never a required llm.asm dependency. |

The strongest opportunity is the combination of **phase-specific execution** and a **typed, versioned model-state contract**. These foundations make offloaded prefill, state compaction, model-to-model handoff, and neural speculation easier to reason about without turning llm.asm into a CUDA-runtime-dependent serving framework.

## Existing llm.asm constraints

The current GPU path is a pure x86-64 NASM host using the CUDA Driver API and embedded PTX; the driver JIT-compiles the PTX. The engine is optimized around a narrow Qwen3-style geometry and a dedicated ternary/Q2 path. The README reports approximately 345 tok/s short-context decode and about 12.2K tok/s 512-token prefill for its documented Ternary-Bonsai configuration.

The existing roadmap already includes agent-aware KV snapshots (R1), Q4 KV work (R3/R6), context extension (R4), batched prompt-lookup/ngram speculation (R8), and Temper (R10).

Consequences:

- CUDA C++/PyTorch/Triton kernels in external projects are not drop-in replacements for the embedded PTX or NASM host.
- New GPU paths should preserve the Driver API / PTX deployment model unless a separate backend is explicitly approved.
- Model-specific features require a checked model/architecture manifest. A feature in Qwen4, Qwen3.8-Flash-Next, or a hybrid model does not automatically apply to the current dense Qwen3/Ternary-Bonsai path.
- Accuracy classes and existing engineering-practice gates remain mandatory. Speed measurements alone do not qualify quantization or sparse-memory changes.

## 1. Ember Engine: execution patterns and state contracts

Repository: https://github.com/Kryzern/ember-engine

The inspected repository contains an Inkling-2 GGUF/DFlash2 path and a Qwen4 EXL3/MTP MoE path. Its main contribution is how it composes optimizations:

1. **Speculation:** DFlash2 and MTP produce several candidates; the target verifies multiple tokens in one forward pass. The DFlash2 route captures target hidden-state taps during prompt processing and initializes the drafter without replaying the prompt.
2. **Adaptive speculation:** serving logic observes acceptance and can shorten the next draft. DFlash2 also retains candidate probability distributions for stochastic verification.
3. **Exact state handoff:** prefill and decode share the same KV/convolution/fill/token state cells. The prefill implementation documents ring geometry, absolute positions, staging/writeback order, and committed versus speculative state.
4. **Memory planning:** activation, projection, attention partial, expert scratch, KV staging, and logits buffers have explicit size categories and lifetime assumptions. Workspace is reused across sequential visits; the planner accounts for simultaneous peak lifetimes.
5. **KV placement:** the Qwen4 path combines quantized hot KV in VRAM, a mapped-host-memory archive, selective staging, and learned QSA sparse indexing. QSA is model-specific and requires a compatible trained indexer.

### Transferable recommendations

- Extend R8 from prompt lookup alone to a drafter interface with batched target verification and optional probability distributions.
- Treat draft state as speculative and disposable. Only target-accepted state advances the public sequence clock.
- Formalize prefill-to-decode invariants and workspace ownership before adding wider verify batches.
- Use a static or bounded memory plan for persistent state, per-sequence state, and transient workspaces.
- Study the Q4 hot/cold layout only after the current Q4 KV accuracy and bandwidth baselines are established.

### Do not transplant

Do not import Ember's model-specific Qwen4 MTP, EXL3, QSA, MoE router, or vision kernels into the current engine. Its published Qwen4 v2.0.0 measurements are for an RTX 5070 Ti 16GB with a custom Qwen4/EXL3/MTP stack and are not directly comparable to llm.asm.

No root LICENSE file was present in the inspected Ember tree. Treat its source as reference-only unless licensing is clarified.

Key files: [DFlash2](https://github.com/Kryzern/ember-engine/blob/main/src/spec/dflash2_impl.cuh), [DSpark drafter](https://github.com/Kryzern/ember-engine/blob/main/src/spec/dspark.cu), [Qwen4 MTP](https://github.com/Kryzern/ember-engine/blob/main/src/qwen4/qwen4_mtp_spec.cuh), [128K KV](https://github.com/Kryzern/ember-engine/blob/main/src/qwen4/qwen4_128k_kv.cuh), [prefill schedule](https://github.com/Kryzern/ember-engine/blob/main/src/prefill/chunk_schedule.h), [memory plan](https://github.com/Kryzern/ember-engine/blob/main/src/prefill/memory_plan.h), [state handoff](https://github.com/Kryzern/ember-engine/blob/main/src/prefill/state_handoff.h).

## 2. Disaggregated quantization: prefill and decode are different workloads

Repository: https://github.com/IST-DASLab/disaggregated-quantization  
Paper: https://arxiv.org/abs/2609.26333

Prompt prefill is a matrix-heavy, highly parallel workload; autoregressive decode is a small-batch, weight/memory-traffic-heavy workload. The best weight/activation representation need not be identical in both phases.

The repository distinguishes:

| Scheme | Prefill path | Decode path | Cost |
|---|---|---|---|
| Format disaggregation | Native compute format, such as NVFP4 | Weight-only/compact path | Shared checkpoint and phase-specific execution |
| Full disaggregation | Separate compute-native prefiller | Existing compact decoder | Additional checkpoint; QADD training |
| Offloaded disaggregated prefill (ODP) | Prefiller streamed from SSD in reusable blocks | Compact decoder remains resident | Storage and block-loading latency; avoids extra device weight residency |

**QADD** uses quantization-aware distillation to train the prefill pathway toward outputs consumed by the decode pathway. Its frozen-decoder option trains a prefill checkpoint around an unchanged decoder.

### Reported results and qualifications

The authors report that their Qwen3.8-27B NVFP4 prefiller improves low-bit IQ1_S results without changing the decoder: MMLU-Pro 29.04% to 61.54%, and MMMU-Pro 24.39% to 59.65%. In a separate llama.cpp TTFT measurement, ODP reduces 8K-context TTFT from 12.27 s to 6.90 s. The repository reports 1.38x–1.78x speedups across measured 4K–32K contexts. These are author-reported measurements on their models, hardware and custom integration—not estimates for llm.asm.

ODP is **weight streaming, not KV-cache offload**. The prefill checkpoint is streamed from SSD through pinned host staging into reusable GPU slots; the decode checkpoint remains available for generation. The reported experiments show the SSD path is poor at short prompts and approaches resident-prefill latency as prompt compute amortizes the storage floor. The repository measures cold-page-cache SSD-to-host-to-GPU floors and uses double buffering.

### Transferable recommendations

1. Start with **format-only specialization** using the same logical checkpoint, if a representation can be decoded and computed efficiently by the available PTX path. This avoids training and duplicate weight storage.
2. Measure prefill and decode independently before deciding whether a second prefill checkpoint is justified.
3. If compact-decoder accuracy loss is material, evaluate a frozen-decoder QADD prefiller as an offline research experiment. It is not a kernel-only optimization.
4. Consider ODP only when a separately trained prefill model demonstrably improves quality/TTFT and cannot fit alongside the decoder.
5. Keep short-context TTFT in the objective. A large-context win that loses badly on normal chat prompts is not automatically an acceptable default.

### Portability and licensing

The repository's NVFP4/CUTLASS/Triton/PyTorch implementations target Blackwell-era compute formats and are not usable as-is in the embedded-PTX Driver API backend. An NVFP4 path needs a separate PTX/JIT feasibility spike and architecture/driver capability checks. No root LICENSE file was found in the inspected repository; do not import its source without permission or licensing clarification.

Key files: [prefill/offload README](https://github.com/IST-DASLab/disaggregated-quantization/blob/main/qad/kernels/prefill/README.md), [offload forward path](https://github.com/IST-DASLab/disaggregated-quantization/blob/main/qad/kernels/prefill/offload_forward.py), [NVFP4 linear](https://github.com/IST-DASLab/disaggregated-quantization/blob/main/qad/kernels/prefill/nvfp4_linear.py), [quantizers](https://github.com/IST-DASLab/disaggregated-quantization/tree/main/qad/quantizers), [frozen decoder](https://github.com/IST-DASLab/disaggregated-quantization/blob/main/qad/quantizers/frozen_decode.py).

## 3. nvdriver: platform transport, not inference logic

Repository: https://github.com/nvdriver/nvdriver

nvdriver is a clean-room no_std Rust Linux kernel driver intended to work with unmodified NVIDIA userspace, including libcuda, NVML, CUDA, PyTorch, NCCL and llama.cpp. Its inference relevance is below the model/kernel layer: GPU bring-up, memory mapping, BAR1, PCIe peer access, DMA ownership and synchronization, UVM/GPUDirect, telemetry, and multi-GPU transport.

### Transferable recommendations

- Maintain a capability-qualified inventory of PCI IDs, compute architecture, BAR1 aperture, P2P topology, peer access, pinned-memory transfer rates and CUDA graph behavior.
- Treat P2P/DMA and host-mapped memory as capabilities that must be measured and verified, not assumptions based on a device name.
- Include transfer latency/bandwidth and graph replay overhead in the execution planner.
- Keep llm.asm dependent on the CUDA Driver API contract; a compatible kernel driver should not require a new inference path.

### Hardware support is uneven

The project documents strong physical Volta validation, including multi-GPU V100 workloads, and physical Ada validation on an RTX 4060. Its support matrix marks Blackwell 2 as partial: two RTX 5060 Ti cards ran CUDA workloads and direct PCIe P2P on a separate development branch, but peer-enabled model suites failed with 256 MiB BAR1 windows. Hopper, Blackwell 1 and Rubin entries remain offline/unicorn-verified rather than physical-silicon-qualified in the inspected matrix.

The repository advertises optional V100 HBM2 clock tuning. Treat this as hardware-risk research, not a default optimization. Do not overclock or change a production server's driver as part of an inference task.

### Applicability

For current Blackwell workstations, the documented support state is not sufficient to recommend replacing the installed NVIDIA driver. Volta has stronger evidence, but the exact board, motherboard, kernel, firmware, BAR layout and workload still require their own gate. A kernel driver can affect display, CUDA, UVM, suspend/resume and recovery.

**Recommendation:** no driver dependency, driver installation, or clock modification in this roadmap. Add optional transport qualification that records stock-driver baselines first and tests only on a disposable/approved host.

License: MIT. Key references: [support/parity matrix](https://github.com/nvdriver/nvdriver/blob/master/docs/PARITY_AND_UNLOCKS.md), [README](https://github.com/nvdriver/nvdriver), [license](https://github.com/nvdriver/nvdriver/blob/master/LICENSE).

## 4. LatentPort: programmable state, compaction and pair-specific transfer

Repository: https://github.com/LatentPort/latentport  
Paper: https://arxiv.org/abs/2609.25053

LatentPort's key abstraction is an immutable inference State, not a string prompt or a KV blob. Its state model distinguishes terminal hidden state (H), attention keys/values (K/V), convolution state (C), recurrent state (R), logical token clock and phase metadata, and exact model/runtime identity.

This is a stronger reference for a future llm.asm state ABI than treating KV as the whole conversation.

### LPCompact-style attention-state compaction

LPCompact uses a learned selector to retain attention KV while preserving original position coordinates, logical clock, recurrent state and convolution state. Its documented default policy offers 4x/8x compaction after a minimum history threshold, protects first/last anchor regions, and selects salient spans. Compaction creates a new immutable state; old states/forks remain valid. Retained positions remain sparse in the logical timeline—the operation does not reset RoPE positions or pretend that a shortened cache is a shorter conversation.

For hybrid models, the design rule is: **compress/select attention memory without discarding the recurrent and convolution endpoints needed to continue the sequence.** The learned selection policy is model-specific and must be qualified against that exact checkpoint. It is not a generic attention-pruning algorithm.

### Cross-model state transfer

LPBridge performs directional, model-pair-specific translation. Its manifests pin exact source/target revisions and architecture metadata. Translation includes numeric/token alignment and strict compatibility checks; unsupported state/layouts are rejected rather than silently replayed. The native Qwen integration exposes H/K/V/C/R as typed fields and uses a versioned C ABI.

The paper's Qwen3.5-4B to Qwen3.5-9B experiment demonstrates that translating attention KV alone leaves a gap; including recurrent and convolution state improves teacher-forced continuation quality. The evidence is one direction and one geometry-matched sibling pair, with 4K teacher-forced continuation. It does not establish general model interchangeability or free-generation equivalence. The native implementation also documents pair/runtime pinning, backend/layout limits, and no generic paged prefix sharing.

### Transferable recommendations

1. Define a versioned, typed state schema with model fingerprint, architecture signature, tokenizer/template identity, rotary policy, logical clock, state components, tensor shapes/dtypes/layouts, original positions, ownership, and checksums.
2. Keep snapshots immutable. Forks may share immutable storage; mutable generation state belongs to a branch/session.
3. Separate dense logical position count from physical retained KV occupancy.
4. Keep recurrent/convolution state complete when compacting attention state for a hybrid architecture.
5. Treat state translation as a separately trained and qualified directional adapter. Require exact model identities and alignment; never infer compatibility from similar tensor dimensions.
6. Reject unsupported sparse state, model pairs, tokenizer mismatches, position policies and ABI revisions. Do not silently replay the entire prefix as a hidden fallback.

### What not to assume

- LatentPort does not establish a universal cross-model memory format.
- Its API docs state native active sequences do not have paged attention-prefix sharing; retained snapshots consume storage and generation transactions are serialized by the single-GPU engine.
- Its native GGUF path is built around a pinned llama.cpp revision and model-specific graph taps/layout conversions. It is not directly embeddable in NASM/PTX.
- Native backend qualification differs by platform/version; do not assume Linux native qualification from Python package availability.

License: Apache-2.0. Key references: [compaction contract](https://github.com/LatentPort/latentport/blob/main/docs/compaction.md), [API/state ownership](https://github.com/LatentPort/latentport/blob/main/docs/api.md), [native ABI](https://github.com/LatentPort/latentport/blob/main/docs/native-abi.md), [Qwen4 state parser](https://github.com/LatentPort/latentport/blob/main/src/latentport/_native/qwen4_state.py), [vLLM integration](https://github.com/LatentPort/latentport/tree/main/integrations/vllm).

## 5. Synthesis and priority

1. **State/memory contracts first.** Typed state metadata, committed/speculative boundaries, ownership and explicit memory-lifetime planning are reusable across snapshots, wider verification, compaction and model transfer.
2. **Extend R8 using Ember's patterns.** Build a model-agnostic drafter interface and batched verifier first; keep prompt lookup/ngram as the initial drafter. Add DFlash2/MTP adapters only for compatible models with available draft weights.
3. **Measure phase specialization before building it.** Benchmark prefill and decode independently. Prototype shared-weight format-specific prefill only when it improves the actual model/hardware workload.
4. **NVFP4 is an optional Blackwell spike.** Prove PTX/JIT support and numerical correctness before proposing a production path. Keep the existing backend as fallback.
5. **ODP is conditional.** Build streamed prefiller blocks only if a separately trained prefill model has a demonstrated quality/TTFT advantage that justifies its SSD floor and engineering cost.
6. **KV compaction is conditional on context pressure.** Qualify a model-specific selector and sparse-position attention path; preserve original positions and all non-attention state.
7. **Cross-model handoff is research, not a runtime promise.** Build only for an explicitly selected model pair with a trained bridge and measurable continuation-quality evidence.
8. **nvdriver remains external.** Benchmark transport and capability information; do not make the inference engine install or require a kernel-driver replacement.

## Explicit non-goals

- Replacing the NASM host with C++/Rust or adopting a CUDA Runtime dependency.
- Copying external CUDA kernels into embedded PTX without independent implementation and numerical tests.
- Shipping NVFP4, QADD, ODP, LPCompact or LPBridge as universal features.
- Treating cross-model state as portable without a trained, directional bridge.
- Replacing the production NVIDIA kernel driver or enabling GPU overclocking.
- Claiming that throughput measured on Ember, DQ or LatentPort predicts llm.asm performance.

## Source and licensing notes

The DQ repository and Ember Engine had no root LICENSE file in the inspected default-branch trees. Do not copy their source into llm.asm unless licensing is clarified. nvdriver is MIT; LatentPort runtime code is Apache-2.0. Model weights and third-party subcomponents retain their own licenses. This research branch contains concepts, implementation targets and citations; it does not import third-party source or model assets.
