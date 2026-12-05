# Model architecture research — Qwen4, LFM2.5 and Inkling

**Snapshot:** 2026-12-05  
**Purpose:** Define two primary model tracks and one existing architecture bring-up track for llm.asm. Model-card claims are publisher claims until reproduced locally.

## Executive direction

Build llm.asm around a small, explicit architecture/backend boundary rather than hard-coding a single model family:
- **Qwen4-35B-A3B:** quality / reasoning flagship and the primary Engram research target.
- **LFM2.5-24B-A2B:** high-throughput, agent-oriented alternative architecture and performance demonstration target.
- **Smaller LFM2.5 family models:** more credible initial mobile/edge deployment candidates than assuming the 24B model fits a phone.
- **Inkling-2-Mini:** retain as a separate looped-MoE architecture research target from the existing R16–R22 plan. Do not merge its architecture-specific requirements into Qwen4 or LFM tasks.

The first runtime milestone is not "support every model." It is a clean architecture inventory, reference execution, and validated common runtime contracts, followed by model-specific vertical slices.

## Qwen4-35B-A3B

Primary reference: [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).

Published model-card architecture summary:
- 35B backbone parameters, approximately 3B active per token.
- Additional approximately 20B n-gram/Engram parameters and approximately 2B MTP component (model-card accounting).
- 40 decoder layers, hybrid Gated DeltaNet and Qwen Sparse Attention (QSA).
- 256 routed experts, top-8 routed plus shared expert per layer.
- Native context up to 1,048,576 tokens.
- Vision encoder is listed in the model card; text-only is the initial runtime scope unless a separate multimodal phase is authorized.

The exact checkpoint revision, tensor inventory, Engram files, MTP layout, tokenizer and chat template must be frozen before implementation. Do not infer runtime memory from active parameter count. The 20B Engram and model weights have separate storage/residency behavior.

### Qwen4 Engram

The published Engram implementation describes a learned n-gram lookup table. The Qwen4 table is approximately 20.5B values with a 128-wide representation and 160,003,584 padded rows. Its lookup/hash/indexing and projection/gating are part of the trained architecture. It is not an ordinary database or arbitrary embedding table.

Unsloth's Qwen4 guide publishes independently swappable Engram artifacts with approximate sizes:
- BF16: 40.96 GB
- Q8_0: 21.76 GB
- Q5_1: 15.36 GB
- IQ4_NL: 11.52 GB

Their reported comparisons indicate Q8_0 is a strong practical candidate relative to IQ4_NL; BF16 should remain a reference rather than being assumed to improve every workload. These are publisher-specific measurements and must be rechecked against the exact model revision and evaluation protocol.

Research tasks:
1. Freeze official BF16/FP16 model and Engram references.
2. Validate Engram tensor names, dimensions, hashing, row selection, projection and gating.
3. Reproduce reference logits with native Engram.
4. Compare Q8_0, Q5_1 and IQ4_NL sidecars independently of weight quantization.
5. Measure disk size, mapped virtual size, resident RAM, VRAM, page faults, lookup latency, cache hit rate and quality.
6. Only then prototype capacity reduction, pruning, mixed precision or alternative table layouts.

## Qwen3.8-Flash-Next Engram transfer

Reference: [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [NVIDIA NeMo architecture coverage](https://docs.nvidia.com/nemo/automodel/nightly/model-coverage/large-language-models/qwen/Qwen3.8-Flash-Next).

Published Engram dimensions differ materially from Qwen4:
- Qwen3.8: approximately 320,001,536 rows × 160 dimensions = 51.2B values.
- Qwen4: approximately 160,003,584 rows × 128 dimensions = 20.5B values.

Therefore direct file substitution, row copying, truncation, or simple dimension slicing is not a valid transfer. Different row counts, widths, tokenization/hash semantics and trained projections make the tables architecture-specific.

The research target is **knowledge transfer**, not binary transplant:
- use Qwen3.8 as a teacher;
- extract token-aligned logits/hidden states or query-response supervision where available;
- generate a Qwen4-compatible training corpus/signals;
- train or distill a Qwen4-shaped Engram;
- evaluate on held-out knowledge, language, code and reasoning tasks;
- compare native Qwen4, Qwen3.8 teacher, VIVERE-only distillation and combined teacher signals.

A larger Qwen4-compatible table or auxiliary table is a later architecture experiment requiring code and training changes, not a quantization setting.

## LFM2.5-24B-A2B

Primary references: [Liquid AI model card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B), [Liquid AI release article](https://www.liquid.ai/blog/lfm2-5-24b-a2b), [official GGUF repository](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF).

Published characteristics:
- 24B total parameters; 2.45B active per token.
- 40 layers: 30 double-gated short-convolution blocks and 10 GQA blocks.
- 64 experts per MoE block, top-4 routing.
- 128K vocabulary and 131,072 context.
- Text-only reasoning model with explicit reasoning behavior.
- Liquid AI reports it as optimized for fast on-device agents; its benchmark and throughput figures are vendor-reported and not llm.asm results.

Why it matters:
- It is a different architecture from Qwen4 and tests architecture independence.
- Short-convolution state and GQA provide a distinct kernel/memory problem.
- Low active parameter count makes it an interesting throughput target, but does not imply low total storage or easy phone deployment.
- Stronger agent/tool-use results on some published benchmarks make it a credible speed-oriented agent profile; it is not uniformly superior to larger models on coding/reasoning benchmarks.

### LFM quantization baseline

Official Liquid AI GGUF includes Q8_0, Q4_K_M and QAD Q4_0 artifacts; ggml-org's GGUF index reports approximate Q4_K_M 14.5 GB, Q8_0 25.5 GB, BF16 48 GB. The official QAD Q4_0 is a quantization-aware-distilled checkpoint and should be compared separately from ordinary post-training quantization.

Test:
1. Official HF/BF16 or FP8 reference where hardware permits.
2. Official GGUF Q8_0 and Q4_K_M.
3. Official QAD Q4_0.
4. Custom quantization only after official baselines.
5. Per-architecture short-convolution and GQA kernels.
6. Sampling/template/reasoning-token behavior exactly as model card specifies.
7. Compare task success and useful tokens/sec, not raw decode speed alone.

Do not assume Qwen's Engram, Gated DeltaNet, QSA, MTP, DFlash2 or prompt template applies to LFM2.5.

## Smaller LFM2.5 models and mobile candidate

Liquid AI's [LFM2.5-2.6B model card](https://huggingface.co/LiquidAI/LFM2.5-2.6B) describes a 2.69B-parameter on-device model with 30 layers (22 double-gated short-convolution blocks and 8 GQA blocks), 128K vocabulary and 131,072 context. Liquid AI reports under 2.5 GB memory on an Apple M5 Max; this is a vendor result and not a prediction for Android/SM6475.

This is a much more credible first mobile model candidate than LFM2.5-24B-A2B. Include it in the first ARM/Android reference matrix alongside smaller available family members. Validate actual GGUF/format availability, model license, tokenizer/template, operator coverage and sustained device behavior before naming it the default.

## Inkling-2-Mini retained track

The existing research note and R16–R22 plan remain authoritative for Inkling. It is a looped MoE with prelude / repeated loop core / coda, pass-indexed state and gated inter-pass communication. The exact checkpoint and adaptation lineage must be verified. Its native DSpark and DFlash2 are distinct speculative methods.

Do not let the LFM and Qwen4 scope invalidate the existing Inkling plan. First establish whether Inkling is still the next model bring-up after the current Ternary-Bonsai baseline or whether the user chooses to reprioritize. No runtime code should be changed based only on this planning branch.

## Cross-model model support contract

A model is supported only when all of these are explicit:
1. architecture ID and revision;
2. tokenizer and chat template;
3. tensor inventory and quantization types;
4. operator/state graph;
5. cache/state layout and lifecycle;
6. sampling/reasoning/tool-call semantics;
7. numerical reference and acceptance suite;
8. tested hardware/software matrix;
9. artifact manifest and license/provenance;
10. documented unsupported features.

"GGUF loads" is not the same as "model supported." A parser can recognize a file while its architecture or tensor formats remain unsupported.

## Model priority recommendation

1. Preserve current Ternary-Bonsai GPU regression baseline.
2. Complete R16 hardware baseline and R18 GGUF parser contract as reusable infrastructure.
3. Bring up one architecture at a time. If the near-term product priority is throughput and edge positioning, start LFM2.5 after a model-card/reference validation spike. If the near-term priority is Engram differentiation, start Qwen4 text-only baseline first.
4. Keep Inkling as a distinct, high-complexity looped-MoE track.
5. Do not implement all three architectures concurrently. Shared infrastructure may be developed once; architecture-specific kernels and state machines stay isolated.
