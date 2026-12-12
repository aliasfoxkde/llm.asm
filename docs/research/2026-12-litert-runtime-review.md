# Google LiteRT and LiteRT-LM: runtime architecture review

**Snapshot:** 2026-12-05  
**Repositories:** [LiteRT](https://github.com/google-ai-edge/LiteRT) and [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM).  
**Status:** Architecture reference; no llm.asm dependency or port is approved here.

## Executive decision

LiteRT is worth a detailed source review, especially LiteRT-LM. Its most valuable ideas are dynamic LoRA slots on a shared base, active-expert MoE execution, prefill/decode expert reuse, disk-backed weight cache, fused hybrid kernels, zero-copy tensor buffers and explicit async/event contracts.

It is not a drop-in replacement for llm.asm's hand-written PTX/CUDA-driver backend. Inspect its designs, reproduce selected mechanisms and port only what improves our measured path.

## 1. LiteRT core vs LiteRT-LM

**LiteRT core** is Google's general compiled-model inference runtime. Its current direction centers on CompiledModel, accelerator selection, async execution, tensor-buffer interoperability and CPU/GPU/NPU backends.

**LiteRT-LM** is the LLM orchestration layer built on LiteRT. It adds text generation, sessions/conversations, sampling, tool calling, multimodal components, KV-cache configuration, speculative decoding and model-bundle loading.

Core-runtime concepts may inform llm.asm's backend and memory contracts. LiteRT-LM provides LLM-specific model loading and scheduling patterns.

## 2. Recent LiteRT optimizations

The LiteRT 2.4.0 release (November 2026) reports:

| Area | Reported LiteRT change | Potential llm.asm insight |
|---|---|---|
| MoE | Executes active experts on CPU/GPU | Avoid materializing or executing unused experts |
| Prefill/decode | Shares expert weights between phases | One residency manager rather than duplicate phase-specific weights |
| Disk cache | Repeat startup reportedly ~30–45s to ~2s; >11 GB less setup memory and ~2.75 GB less CPU RAM | Persistent packed/compiled cache and reusable staged expert weights |
| Hybrid fusion | Fuses ~20 small ops/layer; 58% fewer launches/token; reported gains up to 35% Metal, 23% WebGPU, 18% Android | Profile launch-bound segments and fuse small PTX operations |
| FlashAttention | Extends WebGPU and Android OpenCL long-context support | Study tiling and peak-intermediate-memory reductions |
| 4-bit buffers | Removes offset buffers; reported peak device memory -15–17% and generation +5% | Audit metadata/addressing overhead in packed-weight kernels |
| Zero-copy | Zero-copy weight loading on Apple WebGPU and Android OpenCL | Explicit ownership, residency and event/fence contracts |

These are Google-reported results on LiteRT models/devices, not predicted gains for RTX 5060 Ti, V100 or llm.asm.

A critical MoE distinction: executing only top-k experts reduces compute, but all experts may still occupy storage or be staged. Expert residency, paging and cache misses determine real memory behavior.

## 3. Dynamic LoRA: one base, per-conversation adapter

Reference: [FunctionGemma 270M dynamic LoRA notebook](https://github.com/google-ai-edge/LiteRT-LM/blob/main/colabs/FunctionGemma_270M_2_LoRA_on_LiteRT_LM.ipynb).

The notebook demonstrates:
- one base .litertlm model with reserved low-rank input slots;
- a small .tflite adapter attached at conversation creation through LoraConfig;
- frozen base weights and per-conversation adapter selection;
- comparisons of zero-LoRA, dynamic-LoRA and statically fused variants;
- rank-32 slots in decode and each prefill signature;
- adapter serialization into LiteRT-LM's expected memory-mapped FlatBuffer format with 64 KiB alignment.

This is direct evidence that multiple task profiles need not mean multiple resident full base models. One base can expose adapter slots and a conversation can select a compatible sidecar.

Limitations:
- The demonstrated model is FunctionGemma 270M, not Qwen4-35B-A3B.
- The base must be exported with compatible LoRA slots; arbitrary PEFT adapters cannot be assumed loadable without matching targets, rank, layouts and signatures.
- Dynamic loading is not proof of zero overhead. Measure adapter transfer, low-rank GEMMs, concurrency, memory and cache behavior.
- The artifact's .tflite serializer is LiteRT-specific. Reuse the concept, not the file format.

**llm.asm experiment:** define a static adapter-slot or packed-sidecar contract on a small model, keep base weights resident and select an allow-listed adapter at request boundary. Include effective-target identity in cache keys.

## 4. Speculative decoding and exactness

LiteRT-LM's Python interface documents a speculative-decoding lenience parameter:
- lenience 0: lossless speculative decoding; emitted tokens follow the target distribution;
- lenience greater than 0: a disagreeing draft token may still be accepted, biasing the emitted distribution toward the draft.

For llm.asm, keep exact target semantics as a hard invariant. Do not adopt nonzero lenience for performance.

LiteRT-LM's MTP packaging and controller are useful references, but its support does not prove a generic drafter will retain high acceptance for every LoRA. Test one shared drafter per effective-target family before adding adapter-specific heads.

## 5. Qwen4 LiteRT-LM deployment fit

The LiteRT Community [Qwen4 model card](https://huggingface.co/litert-community/Qwen4-35B-A3B) lists Windows/Linux GPU requirements of 24 GB+ VRAM and CPU-only requirements of 32 GB+ RAM. The current Qwen4 deployment guide describes a .litertlm bundle and TensorRT-RTX for NVIDIA.

Implications:
- RTX 5060 Ti 16 GB is below the published 24 GB GPU requirement.
- Dual 16 GB V100 does not automatically satisfy a single-GPU 24 GB requirement; tensor-parallel and V100 backend support must be established.
- The Qwen4 article/model card does not currently provide a comparable benchmark table against llama.cpp or llm.asm. Do not cite it as a speed result.
- Test a smaller model first; if Qwen4 is attempted, pin bundle/runtime revisions and record startup, memory, context, TTFT and decode.

## 6. Android and Qualcomm NPU

The current LiteRT Qualcomm QNN/HTP list names selected high-end Snapdragon 8 SoCs. The Snapdragon 6 Gen 3 (SM6475) in the 2025 Moto G Stylus is not listed.

Therefore, do not plan on HTP NPU acceleration for that phone without an updated official support entry and a device test. The generic Android CPU and GPU paths remain candidates, but exact Adreno operator coverage, driver behavior and sustained thermals must be measured.

## 7. Adopt, adapt or defer

| Idea | Decision | Reason |
|---|---|---|
| Compiled-model signature/metadata contracts | Adapt | Useful artifact/runtime boundary |
| Dynamic LoRA slots and conversation-level selection | Prototype | Directly addresses shared-base adapter concern |
| Active-expert execution | Adopt conceptually | Core MoE correctness/performance responsibility |
| Shared prefill/decode expert residency | Prototype | Potential memory/startup benefit |
| Disk-backed packed-weight cache | Prototype | Startup and host-memory opportunity |
| Fused hybrid blocks | High-priority inspection | Launch reduction may matter on small ops |
| TensorBuffer zero-copy and event fences | Adapt | Relevant to CPU/GPU staging and future ARM |
| LiteRT as a core llm.asm dependency | Defer | Different graph/runtime and model formats |
| LiteRT-LM as primary RTX inference engine | Benchmark only | Qwen4 card memory requirement exceeds 5060 Ti VRAM; no proven speed lead |
| Qualcomm HTP on SM6475 | Defer/unverified | Exact SoC absent from published list |

## 8. Source-inspection sequence

1. Pin LiteRT/LiteRT-LM commits and compatible bundle version.
2. Trace MoE expert execution, residency, prefill/decode sharing and disk cache.
3. Inspect fused hybrid GPU boundaries for Qwen3.5/LFM2.5.
4. Trace dynamic LoRA slot conversion and LoraData buffer handling.
5. Trace MTP draft/verifier exactness and backend caveats.
6. Inspect CompiledModel, TensorBuffer, async RunAsync, events/fences and backend plugin interfaces.
7. Build a small-model comparison and port one isolated optimization only when the baseline bottleneck matches.

## 9. References

- [LiteRT core](https://github.com/google-ai-edge/LiteRT)
- [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)
- [LiteRT 2.4.0 release notes](https://github.com/google-ai-edge/LiteRT/releases)
- [FunctionGemma dynamic LoRA notebook](https://github.com/google-ai-edge/LiteRT-LM/blob/main/colabs/FunctionGemma_270M_2_LoRA_on_LiteRT_LM.ipynb)
- [LiteRT-LM Qwen4 model card](https://huggingface.co/litert-community/Qwen4-35B-A3B)
- [LiteRT-LM Qwen4 deployment article](https://huggingface.co/blog/litert-community/qwen4-in-litertlm)
- [LiteRT CompiledModel API](https://ai.google.dev/edge/litert/overview)
- [LiteRT TensorBuffer API](https://github.com/google-ai-edge/LiteRT/tree/main/litert/cc)
- [Qualcomm QNN supported SoCs](https://ai.google.dev/edge/litert/next/qualcomm)
- [Build-your-own LiteRT backend guide](https://github.com/google-ai-edge/LiteRT/blob/main/litert/BUILD_YOUR_OWN_BACKEND.md)
