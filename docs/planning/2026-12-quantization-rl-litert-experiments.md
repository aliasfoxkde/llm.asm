# Quantization, RL training and LiteRT experiment plan

**Plan date:** 2026-12-05  
**Branch:** research/adapter-aligned-speculation-engram  
**Status:** Proposed research and experiment plan; no runtime feature or benchmark is claimed implemented.

## 1. Decisions to preserve

1. Keep one authoritative target model and token-commit path.
2. Do not create one full deployment or drafter per LoRA by default.
3. Compare one joint domain LoRA, a small portfolio and a shared-base logical router before selecting a specialization design.
4. Treat the adapter as part of the effective target identity. Speculative proposals must be verified by that exact target.
5. Reuse public quantizers, recipes, adapters and runtimes where legally and technically compatible; reimplement only the necessary method or kernel.
6. Optimize quality-constrained successful task time, not parameter count, reward or accepted-draft tokens alone.

## 2. Adapter and speculative-decoding compatibility strategy

### Concern

A domain LoRA changes the target distribution. A drafter trained on the unadapted base may therefore lose acceptance when used with an adapted target. Router selection also creates overhead and may fragment the adapter/drafter/KV cache.

This is a real risk, but it does not prove that every LoRA needs its own drafter.

### Required comparison

| Arm | Target | Proposal source | Question |
|---|---|---|---|
| S0 | Base | None | Authoritative target-only baseline |
| S1 | Base | Base-trained shared drafter | Baseline speculative benefit |
| S2 | Base + adapter A | Same shared drafter | Does the shared drafter remain useful? |
| S3 | Base + adapter B | Same shared drafter | Is acceptance profile-dependent? |
| S4 | Base + selected adapter | N-gram/prompt lookup | Can a no-weight proposal source beat a draft model? |
| S5 | Base + selected adapter | Shared drafter conditioned on adapter/profile ID | Can one drafter learn multiple effective targets? |
| S6 | Base + selected adapter | Shared drafter plus small profile-specific head/LoRA | Does a cheap specialization fix acceptance? |
| S7 | Base + selected adapter | Separate drafter | Upper-bound comparison, not default architecture |
| S8 | Base + selected adapter | No speculation | Is drafting net-negative for this profile? |

Run greedy exactness and sampling-distribution tests on each compatible arm. Measure draft time, target verification, accepted length by position, synchronization/cache cost, committed tok/s, TTFT, p50/p95 inter-token latency and total successful task time.

### Decision rule

Use one shared drafter while its net end-to-end benefit remains positive and quality/correctness gates pass across selected adapter profiles. Try a profile-conditioned shared drafter before an adapter-specific head. Add a small adapter-specific drafter component only when a repeated, high-volume profile has materially worse acceptance and the extra component has a measured positive return. A separate full drafter is the last resort.

The control-plane router should begin with a deterministic or lightweight request-level profile decision, not a separate expensive LLM router. The APEX speculation paper suggests the controller can choose among shared drafter, n-gram and no speculation and adjust draft length from verifier feedback. This is an experiment hypothesis; the published APEX implementation and speedups are not llm.asm results.

## 3. Quantization experiment sequence

### Stage Q0 — exact source and baseline

- Freeze base model, tokenizer, format, artifact hashes and software versions.
- Inventory every tensor, role, shape, expert index, current quant type and runtime kernel.
- Capture BF16/reference or strongest available baseline.
- Build a multi-domain calibration and disjoint evaluation split.

### Stage Q1 — accessible MoE-aware allocation

- Implement an offline tensor-role/layer-sensitivity report inspired by APEX.
- First compare uniform precision to role-based precision using already supported quant formats.
- Evaluate routed experts, shared experts, attention/state-space, router/gating, embeddings, output head and edge layers separately.
- Do not blindly port Qwen3.5's first/last-five-layer rule to Qwen4.

### Stage Q2 — calibrated quantization

- Reproduce GPTQ and AWQ/AutoRound reference checkpoints on the same calibration data and target model.
- Compare GPTQ group size, symmetric/asymmetric, damping, activation ordering and group-aware ordering.
- Validate exact packed format and runtime decoder support before attempting llm.asm loading.

### Stage Q3 — bit-budget optimization

- Build distortion-vs-bits curves for candidate tensor groups.
- Add RCO-style knapsack allocation at fixed average bpw / total bytes.
- Compare uniform, APEX-style, RCO-style and composed APEX+RCO profiles.
- Keep domain holdout regressions visible; average KL cannot hide structured-JSON or tool-use degradation.

### Stage Q4 — extreme low-bit exploration

- Reproduce CAT-Q and RoleQ first on a small model with mature kernels.
- Measure quantization conversion cost and inference kernel cost.
- Only test larger MoE targets if the small-model path is stable and memory benefits matter.
- Treat TRQ as adjacent prior art and TRIQ as unresolved until its exact source is supplied.

### QX acceptance

A quantization proposal advances only when equal-bpw or equal-memory comparisons show improvement on held-out quality, and the runtime can execute the exact tensor format without a slower dequant path erasing the gain.

## 4. RL and domain-adapter experiment sequence

### Stage RL0 — task and verifier design

Choose one real workload family and build:
- frozen task splits;
- base model baseline;
- exact/graded verifier and false-positive analysis;
- reward components and bounds;
- general/OOD regression tasks;
- data provenance/license manifest.

### Stage RL1 — reuse then supervised adapter

- Audit public adapters and domain recipes first.
- Reproduce the best compatible public adapter.
- Compare SFT/QLoRA against base.
- Train only when public artifacts fail to cover a measured task gap.
- Keep joint multi-domain LoRA vs specialist portfolio as matched-budget experiments.

### Stage RL2 — outcome-based policy optimization

- Add GRPO for reliable verifiable rewards.
- Keep PPO/DPO where their reward/preference requirements fit better.
- Compare DAPO/Dr.GRPO/GSPO only when the associated failure mode is observed.
- Retain held-out checkpoint selection and reward-hacking tests.

### Stage RL3 — distribution-aware use of external data

- Compare SFT→GRPO to offline+on-policy mixtures.
- Prototype the APEX RL alignment test as a filter/gate on public examples, teacher traces and VIVERE data.
- Sweep offline-data ratio and selection threshold on validation data only.
- Record whether filtered data improves generalization or simply removes difficult examples.

### RL acceptance

Training reward is not the primary metric. Advance only with held-out domain gains, acceptable general/OOD regression, verified reward integrity, and improved successful-task quality/cost.

## 5. LiteRT source-inspection and benchmark sequence

LiteRT and LiteRT-LM are separate from llm.asm's native backend. Use them as reference implementations and optional comparison runtimes.

1. Pin LiteRT/LiteRT-LM commits and compatible model bundles.
2. Inspect MoE active-expert dispatch, shared prefill/decode residency and disk cache.
3. Inspect hybrid operator fusion in Qwen3.5/LFM2.5 paths.
4. Trace the FunctionGemma dynamic LoRA export: reserved slots, per-conversation adapter selection, adapter buffer alignment and model signatures.
5. Inspect MTP verifier exactness and model/backend support. Preserve lossless verification; reject any setting that changes the target output distribution.
6. Inspect CompiledModel, TensorBuffer, RunAsync, event/fence and backend-plugin contracts.
7. Benchmark one smaller LiteRT-LM model on DEVONE and the exact Android handset before attempting the 35B Qwen4 bundle.
8. Port one isolated concept only when llm.asm telemetry shows the same bottleneck.

The current published Qwen4 LiteRT model card requires 24 GB+ VRAM for Windows/Linux GPU; the 16 GB RTX 5060 Ti is below that stated requirement. The two V100 cards are not assumed compatible with the advertised NVIDIA TensorRT-RTX path. Current Qualcomm QNN/HTP device lists do not include Snapdragon 6 Gen 3 / SM6475, so no NPU support is assumed for the Moto G Stylus.

## 6. Combined experiment: adapter + quantization + recurrence + drafter

Keep each factor separate initially. The sequence should be:

1. BF16/base-only reference.
2. Quantized base-only reference.
3. Base + adapter.
4. Quantized base + the same adapter.
5. Adapter merged then quantized vs adapter runtime-applied to quantized base.
6. Pruned base + adapter compatibility.
7. Looped target + adapter.
8. Effective target + shared drafter.
9. Effective target + conditioned drafter or small specialized head, only if required.

For every arm, record exact effective-target identity: base revision/hash, adapter IDs/hash/order/scales, quantization manifest, pruning manifest, loop sidecar/depth and tokenizer/template. Cache identity and drafter identity must use the same profile.

## 7. Execution order and boundaries

The existing P0/P1/P2 baseline/contract work remains a prerequisite for runtime changes. Research-only source audits can run in parallel. Do not launch several heavy GPU training or quantization jobs at once.

- QX tasks own quantization and expert-pruning experiments (QX-18..QX-24).
- RL tasks own verifier/reward/data/training-method experiments.
- AD tasks own domain adapter portfolio and request router.
- X tasks own speculative draft/verify compatibility.
- LT tasks own LiteRT source audit and external runtime comparisons.
- R23/R35/R36/W remain the scheduler/worker path.

No task in this document closes or replaces earlier task IDs. All new tasks begin todo.
