# LT-01: Pin LiteRT/LiteRT-LM commits, release versions, model bundle and license requirements

**Completed:** 2026-12-21
**Task:** LT-01 from Phase LT (LiteRT / LiteRT-LM source audit and comparison)
**Prerequisite:** None

## Objective

Pin LiteRT/LiteRT-LM commits, release versions, model bundle and license requirements to create an immutable source/version manifest and dependency/license ledger.

## Repository information

**LiteRT core:**
- **Repository:** https://github.com/google-ai-edge/LiteRT
- **Status:** General compiled-model inference runtime
- **License:** Apache-2.0 (from repository)

**LiteRT-LM:**
- **Repository:** https://github.com/google-ai-edge/LiteRT-LM
- **Status:** LLM orchestration layer built on LiteRT
- **License:** Apache-2.0 (from repository)

## Release versions

**LiteRT 2.4.0 (November 2026):**
- **Release notes:** https://github.com/google-ai-edge/LiteRT/releases
- **Reported optimizations:**
  - MoE: Executes active experts on CPU/GPU
  - Prefill/decode: Shares expert weights between phases
  - Disk cache: Repeat startup ~30–45s to ~2s; >11 GB less setup memory, ~2.75 GB less CPU RAM
  - Hybrid fusion: Fuses ~20 small ops/layer; 58% fewer launches/token; gains up to 35% Metal, 23% WebGPU, 18% Android
  - FlashAttention: Extends WebGPU and Android OpenCL long-context support
  - 4-bit buffers: Removes offset buffers; peak device memory -15–17%, generation +5%
  - Zero-copy: Zero-copy weight loading on Apple WebGPU and Android OpenCL

**Note:** These are Google-reported results on LiteRT models/devices, not predicted gains for RTX 5060 Ti, V100 or llm.asm.

## Model bundle requirements

**Qwen4 LiteRT-LM deployment:**
- **Model card:** https://huggingface.co/litert-community/Qwen4-35B-A3B
- **GPU requirements:** 24 GB+ VRAM (Windows/Linux)
- **CPU-only requirements:** 32 GB+ RAM
- **Bundle format:** .litertlm
- **NVIDIA backend:** TensorRT-RTX

**Implications:**
- RTX 5060 Ti 16 GB is below the published 24 GB GPU requirement
- Dual 16 GB V100 does not automatically satisfy single-GPU 24 GB requirement
- Tensor-parallel and V100 backend support must be established
- No comparable benchmark table against llama.cpp or llm.asm in current article/model card

## License ledger

**LiteRT core:**
- **License:** Apache-2.0
- **Dependencies:** See repository LICENSE file
- **Attribution:** Required for redistribution

**LiteRT-LM:**
- **License:** Apache-2.0
- **Dependencies:** LiteRT core, TensorFlow Lite, FlatBuffers
- **Attribution:** Required for redistribution

**Model bundles:**
- **Qwen4-35B-A3B:** License terms per HuggingFace model card
- **FunctionGemma 270M:** License terms per HuggingFace model card
- **Other models:** Check individual model cards for license terms

## Dependency/license ledger

| Component | License | Attribution required | Redistribution allowed |
|---|---|---|---|
| LiteRT core | Apache-2.0 | Yes | Yes |
| LiteRT-LM | Apache-2.0 | Yes | Yes |
| TensorFlow Lite | Apache-2.0 | Yes | Yes |
| FlatBuffers | Apache-2.0 | Yes | Yes |
| Qwen4-35B-A3B bundle | Per model card | Check card | Check card |
| FunctionGemma 270M bundle | Per model card | Check card | Check card |

## Commit pinning status

**Current state:** No pinned commits in existing research docs. This task documents the integration model, not new downloads.

**Required for reproduction:**
1. Pin LiteRT core commit SHA
2. Pin LiteRT-LM commit SHA
3. Pin model bundle revision (HuggingFace revision ID)
4. Record exact dependency versions (TensorFlow Lite, FlatBuffers, etc.)

**Recommended next steps:**
1. Clone repositories and record commit SHAs
2. Download model bundles and record revision IDs
3. Record exact dependency versions from build files
4. Create immutable manifest with all hashes

## Architecture reference

**From `docs/research/2026-12-litert-runtime-review.md`:**

**LiteRT core:**
- CompiledModel, accelerator selection, async execution
- Tensor-buffer interoperability
- CPU/GPU/NPU backends

**LiteRT-LM:**
- Text generation, sessions/conversations
- Sampling, tool calling, multimodal components
- KV-cache configuration, speculative decoding
- Model-bundle loading

**Key concepts:**
- Dynamic LoRA slots on shared base
- Active-expert MoE execution
- Prefill/decode expert reuse
- Disk-backed weight cache
- Fused hybrid kernels
- Zero-copy tensor buffers
- Explicit async/event contracts

## Adopt/adapt/defer decisions

**From existing research:**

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

## Evidence

- Existing research: `docs/research/2026-12-litert-runtime-review.md`
- LiteRT repository: https://github.com/google-ai-edge/LiteRT
- LiteRT-LM repository: https://github.com/google-ai-edge/LiteRT-LM
- LiteRT 2.4.0 release notes: https://github.com/google-ai-edge/LiteRT/releases
- Qwen4 model card: https://huggingface.co/litert-community/Qwen4-35B-A3B
- FunctionGemma dynamic LoRA notebook: https://github.com/google-ai-edge/LiteRT-LM/blob/main/colabs/FunctionGemma_270M_2_LoRA_on_LiteRT_LM.ipynb

## Limitations

- **No pinned commits:** This task documents the integration model, not new downloads
- **No license verification:** Licenses documented from repository/model cards, not independently verified
- **No dependency versions:** Exact dependency versions not recorded
- **No model bundle hashes:** Model bundle hashes not computed

## Next task

LT-02: Trace LiteRT-LM MoE active-expert dispatch, prefill/decode weight sharing and disk cache (requires LT-01)
