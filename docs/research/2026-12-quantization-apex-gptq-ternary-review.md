# Quantization research: APEX, GPTQ, RCO and low-bit methods

**Snapshot:** 2026-12-05  
**Status:** Research review; external results remain publisher claims until reproduced.  
**Target:** Qwen4-35B-A3B when supported; smaller compatible models for initial method bring-up.

## Executive direction

Do not begin by inventing a quantizer. Reuse existing tools and combine their strongest ideas:

1. APEX-style tensor-role and layer-sensitivity assignment.
2. GPTQ, AWQ and AutoRound as calibrated within-tensor baselines.
3. RCO-style budget allocation across tensor groups under a fixed average bpw.
4. Kernel-aware validation to establish whether compression also improves latency.
5. CAT-Q and RoleQ as later extreme-compression research, initially on smaller models.

The acceptance target is higher task quality at equal memory, or lower memory at equal quality, followed by end-to-end speed measurement. A format that lacks an efficient llm.asm kernel is not a practical optimization.

## 1. APEX names are ambiguous

APEX refers to several unrelated works. Keep their namespaces distinct:

| Work | Subject | Relevance |
|---|---|---|
| APEX: Adaptive Precision for Expert Models | MoE mixed-precision quantization | High |
| APEX: Adaptively Balancing Off-Policy Guidance and On-Policy Exploration | SFT/RL training control | High for adapter training |
| APEX: Speculate Smarter, Not Deeper | Adaptive speculation-method and draft-depth controller | High for drafter strategy |
| APEX: Adaptive Expert Prefetching | Confidence-aware predictive MoE expert loading | Conditional on offload bottlenecks |
| MoE-APEX: Adaptive Precision Expert Offloading | Uses lower-precision expert variants on selected cache misses and manages expert loading/caching | High if expert offload is needed |
| NVIDIA Apex | PyTorch mixed-precision and distributed-training utilities | Different software project |

## 2. APEX: Adaptive Precision for Expert Models

Source: [LocalAI APEX report and implementation](https://github.com/localai-org/apex-quant).

The report evaluates Qwen3.5-35B-A3B and assigns precision by tensor role and layer position:

- **Routed expert matrices:** account for most parameters, but only a top-k subset is active for a token. The authors report that these weights tolerate more aggressive quantization than always-active components.
- **Shared experts:** always active and more heavy-tailed in the evaluated model; APEX assigns higher precision.
- **Attention/SSM:** comparatively small parameter share but influential dense components; kept at higher precision.
- **Layer position:** first and last five layers are protected relative to middle layers in the reported 40-layer Qwen3.5 experiment.
- **Calibration:** diverse chat, code, reasoning and tool-calling data rather than a Wikipedia-only calibration set.

APEX reports several deployment tiers from 21.3 GB to 12.2 GB using stock llama.cpp per-tensor precision assignment without custom inference kernels. Treat its benchmark numbers as Qwen3.5-specific publisher results, not predicted Qwen4 or RTX 5060 Ti results.

**Transferable idea:** classify tensor roles, measure sensitivity by layer and expert, then emit an auditable per-tensor precision manifest. Protect always-active components until calibration supports lowering them. Search for edge-layer sensitivity boundaries on the actual model instead of assuming the reported 5+5 rule transfers.

A useful nuance: inactive experts do not affect a particular token's forward pass, but selected experts do. This is a statistical/sensitivity argument, not permission to quantize every expert aggressively.

## 3. GPTQ and related calibration methods

Sources: [GPTQModel](https://github.com/ModelCloud/GPTQModel), [Transformers GPTQ guide](https://huggingface.co/docs/transformers/main/quantization/gptq), [GPTQModel activation-order documentation](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ).

GPTQ is post-training, layer-wise quantization. It uses calibration activations and approximate second-order/Hessian information, quantizes weights sequentially, and compensates remaining weights for error introduced by earlier rounding. It is a strong low-bit baseline, but the GPTQ label does not identify one universal packed format or runtime kernel.

Compare:
- bits, group size, symmetric/asymmetric grids and damping;
- activation ordering (desc_act) and group-aware ordering;
- static versus dynamically fitted group parameters;
- modules intentionally left at higher precision;
- exact packed format and available inference kernels.

Activation ordering can improve accuracy but may alter memory access and runtime speed. Evaluate quantization quality and runtime layout as separate dimensions.

Other relevant methods:
- **AWQ:** activation-aware salient-channel scaling; useful 4-bit weight-only baseline.
- **AutoRound:** optimized rounding with calibration.
- **HQQ / Quanto / bitsandbytes:** practical alternatives with different calibration, hardware and fine-tuning support.
- **QuIP# / AQLM / SpQR / SqueezeLLM / HIGGS / SINQ / VPTQ:** specialized low-bit or codebook methods; inspect their exact artifacts and kernel requirements before porting.

Use the current [Transformers quantization-method selection guide](https://huggingface.co/docs/transformers/en/quantization/selecting) to narrow candidates. Its hardware support is not evidence of llm.asm format support.

## 4. Combining APEX and RCO

The reviewed Radiance IQ4.3R-RCO example allocates an exact average bit budget across tensor/layer groups, selecting more bits where measured distortion justifies it.

A useful synthesis separates three problems:

1. **Which groups matter?** APEX-like role and layer-sensitivity analysis.
2. **How should each group be quantized?** GPTQ/AWQ/RTN or a codebook method.
3. **Where should the finite bit budget go?** RCO-style knapsack/dynamic programming using measured distortion curves.

At equal bpw, compare uniform quantization, APEX role-based assignment, RCO allocation and their composition. Evaluate held-out KL/top-1/PPL and actual task accuracy by domain.

## 5. CAT-Q, RoleQ, TRQ and TRIQ

### CAT-Q

[CAT-Q: Cost-efficient and Accurate Ternary Quantization for LLMs](https://proceedings.mlr.press/v306/wang26dr.html) is an ICML 2026 post-training ternarization method using learnable modulation and softened ternarization. Its reported 1.7B–8B results use 512 calibration examples; its larger 14B–235B conversions use 8 A100-80GB GPUs over 8–60 hours.

This is not zero-cost quantization. Start with a smaller model and measure conversion cost, output quality and whether ternary kernels actually improve speed.

### RoleQ

[RoleQ: Role-Aligned Scales for Converting Language Models to Ternary](https://arxiv.org/abs/2610.21808) assigns scale axes according to functional transformer-unit roles (reading from or writing to the residual stream), rather than following matrix rows and columns mechanically. Its authors report a structural rule without calibration/search on models through 14B.

The useful hypothesis is that scale placement can follow architecture semantics. Qwen4 HyperConnections, GDN/QSA and expert projections need an explicit mapping and tests; the published rule cannot simply be assumed valid.

### TRQ

TRQ (Ternary Residual Quantization) is separate from TRIQ. Record it as adjacent residual/correction-style quantization prior art, but do not implement until an LLM-specific pipeline, representation and reproducible comparison are identified.

### TRIQ

The exact LLM quantization method meant by “TRIQ” could not be verified. The readily identifiable project named triq implements a Transformer for Image Quality Assessment, not LLM quantization. Do not silently substitute TRQ, CAT-Q or another acronym. Add the exact TRIQ paper/repository URL when known and audit that source.

## 6. Two other APEX works with direct system relevance

### APEX: Speculate Smarter, Not Deeper

[arXiv:2610.07780](https://arxiv.org/abs/2610.07780) selects among EAGLE-3, n-gram and draft-model speculation per request, then adjusts draft depth at each verification block using recent verifier feedback and execution cost.

For adapter profiles, the key hypothesis is a controller that chooses **shared drafter, n-gram, or no speculation**, then adjusts draft length according to measured acceptance and overhead. This is a better first experiment than creating one full drafter per LoRA. The paper's vLLM/Qwen3-8B speedups are not portable benchmarks.

### APEX: Adaptive Expert Prefetching

[Adaptive Expert Prefetching for Memory-Efficient Edge MoE Inference](https://arxiv.org/abs/2608.11688) studies predicting candidate expert weights and staging them ahead of use, overlapping expert I/O with independent attention/compute.

Only prioritize this after telemetry shows expert paging/offload on the critical path. The paper's correctness-preserving path retains exact top-k semantics by fetching misses; its optional stall-free path can use available experts and must be treated as an approximation/quality trade-off, not an exact optimization.

### MoE-APEX: Adaptive Precision Expert Offloading

[MoE-APEX, ASPLOS 2026](https://doi.org/10.1145/3779212.3790187) is a separate system. It addresses slow expert cache misses by providing lower-precision variants for less-critical experts and combines token-level dynamic loading, layer-level prefetching and sequence-level cost-aware caching. The authors report 1.34×–9.75× decode speedups over the offloading baselines they evaluate. This is especially relevant to a model that cannot keep all experts in VRAM. It should be compared only after we have expert-residency and miss-stall telemetry; its published result is on its own edge devices/models and is not an llm.asm speed forecast. It also introduces a quality/precision substitution policy that must be separately tested against exact target logits and task success.

## 7. Quantization evaluation contract

Freeze model revision/hash, tokenizer/template, calibration data and split hashes, per-tensor inventory, quantizer commit/parameters, output hashes, runtime/kernel, driver/hardware, KV format, context, sampling and concurrency.

Measure:
- logits/KL/top-1/PPL and domain task success;
- prefill and single-stream committed decode tok/s;
- p50/p95 inter-token latency;
- peak VRAM/RAM, disk size, startup and energy;
- exact tensor layout and any dequantization/packing cost.

Run equal-bpw comparisons and equal-runtime/memory comparisons. Do not add pruning, quantization and speculative speedups as independent factors; measure the composed target.

## 8. Priority

| Priority | Experiment | Rationale |
|---|---|---|
| 1 | APEX-style role classification and layer sensitivity | Low-risk; builds on tensor inventory |
| 2 | GPTQ/AWQ/AutoRound matched-budget baselines | Mature calibration references |
| 3 | RCO-style exact budget allocator | Optimizes precision after sensitivity curves exist |
| 4 | APEX adaptive speculation controller | Reduces drafter proliferation and wasted proposals |
| 5 | APEX RL alignment gate | Safer reuse of external demonstrations |
| 6 | CAT-Q/RoleQ on small models | Promising, but new format/kernel implications |
| 7 | Expert prefetch | Only after offload telemetry |
| 8 | TRQ/TRIQ follow-up | Await exact LLM-specific TRIQ source |

## 9. References

- [APEX Adaptive Precision for Expert Models](https://github.com/localai-org/apex-quant)
- [GPTQModel](https://github.com/ModelCloud/GPTQModel) and [ordering documentation](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ)
- [Transformers quantization methods](https://huggingface.co/docs/transformers/en/quantization/selecting)
- [Radiance RCO specification](https://codeberg.org/StillDeadcode/radiance)
- [CAT-Q / BitTern](https://proceedings.mlr.press/v306/wang26dr.html)
- [RoleQ](https://arxiv.org/abs/2610.21808)
- [APEX: Speculate Smarter, Not Deeper](https://arxiv.org/abs/2610.07780)
- [APEX: Adaptive Expert Prefetching](https://arxiv.org/abs/2608.11688)
- [MoE-APEX: Adaptive Precision Expert Offloading, ASPLOS 2026](https://doi.org/10.1145/3779212.3790187)
- [APEX: Off-Policy Guidance and On-Policy Exploration](https://aclanthology.org/2026.findings-emnlp.329/)
- [TRIQ: Transformer for Image Quality Assessment](https://arxiv.org/abs/2101.01097) — name collision, not an LLM quantizer.
