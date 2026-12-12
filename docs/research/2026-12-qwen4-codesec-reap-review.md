# Qwen4 CodeSec-REAP-25pct: expert pruning and domain-specialization review

**Research snapshot:** 2026-12-05  
**Model listing:** [MubitLabs/Mubit-Qwen4-35B-A3B-CodeSec-REAP-25pct](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-CodeSec-REAP-25pct)  
**Status:** REAP method and related literature independently reviewed. The Mubit model card and file manifest were not retrievable during this review; model-specific details below are marked unverified.

## 1. Executive summary

The model name suggests a Qwen4-35B-A3B variant with:
- **REAP:** Router-weighted Expert Activation Pruning, which structurally removes low-contribution experts from a sparse Mixture-of-Experts model.
- **25pct:** likely a 25% expert-pruning ratio.
- **CodeSec:** likely a code-security-oriented specialization or calibration profile, but its exact meaning is not confirmed from the Mubit card.

Do not assume the name proves the exact implementation. Before adopting the checkpoint, verify its model card, immutable revision, base model hash, config, expert count per layer, router shape, calibration data, quantization, changed tensors, license and evaluation protocol.

The underlying REAP algorithm is an ICLR 2026 method. It scores each expert using the router gate multiplied by the norm of the expert output, averaged over tokens on which that expert was actually selected. Its objective is to remove experts that contribute little when the router specifically chooses them—not simply experts that are rarely used.

**Key conclusions:**
1. REAP reduces the resident weight footprint of a MoE.
2. A 25% expert prune is not a 25% reduction in the whole model and does not automatically reduce per-token compute by 25%.
3. If Qwen4 retains top-8 routing after pruning, the model would still execute eight routed experts per token; the candidate pool would simply shrink from 256 to 192.
4. Domain-specific pruning may create a smaller CodeSec specialist, but can degrade general capabilities. Keep a general fallback.
5. Compare REAP with HOPE and RAZOR, not just frequency pruning.
6. A promising llm.asm direction is workload-aware, interaction-aware expert pruning composed with sensitivity-aware quantization and target-aligned adaptation/speculation.

## 2. What the listing appears to represent

The identifier contains three claims/inferences:

| Name component | Likely meaning | Verification state |
|---|---|---|
| Qwen4-35B-A3B | Qwen4-35B-A3B architecture/base | Name says this; exact base revision unverified |
| CodeSec | Code-security domain or specialization | Inference from name only; actual data/recipe unverified |
| REAP-25pct | 25% REAP expert pruning | Strong inference from name; exact sparsity scope/config unverified |

Hugging Face did not expose the Mubit model card, README or file manifest to the inspection tool. This review therefore does **not** claim that the uploader used CodeSec-Pairs, any particular CWE dataset, exactly 192 experts per layer, or any specific benchmark result.

The official Qwen4 architecture has 40 decoder layers, 256 routed experts in its MoE layers, eight routed experts selected per token and a shared expert. It also contains four residual streams, hybrid Gated DeltaNet/Qwen Sparse Attention, PLE, MTP and vision components. Verify the exact source config before computing artifact expectations.

### Expected shape if it follows standard per-layer REAP-25%

If all 40 MoE layers have 256 routed experts and 25% is applied independently per layer:

| Quantity | Before | Expected after 25% prune |
|---|---:|---:|
| Routed experts per MoE layer | 256 | 192 |
| Removed per layer | — | 64 |
| Total routed experts across 40 layers | 10,240 | 7,680 |
| Routed experts selected per token | 8 | likely still 8 |
| Shared expert | present | expected to remain |

This is an expectation based on the standard method and model name—not a verified description of Mubit’s checkpoint. The actual artifact may use a different sparsity scope or routing change.

## 3. REAP explained simply

A Mixture-of-Experts model has many small specialist networks called **experts**. For each token, a router picks a small group and combines their outputs.

REAP asks: *When this expert is selected, how much does it actually contribute to the combined layer output?*

For expert j, the paper defines:

\[
S_j=\frac{1}{|\mathcal{X}_j|}\sum_{x\in\mathcal{X}_j}
g_j(x)\,\|f_j(x)\|_2
\]

Where:
- x is a calibration token;
- Xj is the set of tokens for which expert j was selected;
- gj(x) is the router gate weight assigned to the expert;
- fj(x) is the expert's output vector;
- the L2 norm measures the magnitude of that output.

In plain English:
- The router gate tells us how strongly the model wants the expert's contribution.
- The activation norm tells us how large that contribution is.
- Their product estimates how much the expert contributes to the layer output.
- REAP averages this only over tokens where the expert is active.
- Experts with the lowest resulting scores are candidates for removal.

The conditional average matters. A specialist that is rarely selected can still be important when selected. A simple frequency counter could remove it merely because it is uncommon.

### What calibration means

Calibration is a representative sample of inputs passed through the model so the pruning code can observe:
- which experts get selected;
- how strongly the router weights them;
- their output magnitudes;
- how these patterns vary by layer and task domain.

REAP uses forward-pass observations; its core saliency measurement does not require gradients or a full fine-tuning run. But the calibration dataset matters enormously. If the data never exercises an important security or agentic behavior, the resulting scores cannot protect that behavior.

### Why pruning is not merging

Pruning removes an expert and lets the router work with the remaining experts. Merging combines multiple experts' weights into replacement networks.

The REAP paper argues that merging can destroy the router's fine-grained ability to choose between distinct expert functions. Pruning retains the surviving experts as they were and reduces the router's candidate pool. In the studied generative workloads, REAP often performed better than expert merging.

## 4. What savings should we expect?

The main benefit is reducing the number of resident expert weights.

Distinguish:
1. **Total model parameters:** all experts and non-expert components.
2. **Resident weights:** tensors kept in GPU/host memory for execution.
3. **Active parameters per token:** experts and other components actually executed.
4. **Per-token FLOPs:** operations required to produce a token.

Pruning 25% of routed experts removes 25% of the routed-expert pool, not 25% of all model parameters. Qwen4 also has non-expert weights, shared experts, attention, gated residual streams, PLE, embeddings, MTP and vision components.

If the model continues selecting eight experts per token, those eight expert MLPs still run. Per-token expert compute is therefore approximately unchanged. What changes is the candidate pool and the storage footprint.

Possible system-level benefits:
- lower VRAM/RAM requirements;
- less weight I/O if the deployment streams or pages experts;
- more room for KV cache, draft weights or higher-precision components;
- more concurrent sessions within the same memory budget;
- reduced paging/transfer pressure;
- possible throughput gains if the unpruned model is memory-capacity or weight-movement bound.

None of these guarantees faster decode. If the runtime already keeps the full expert pool resident and is compute-bound, per-token work may be very similar.

**Required experiment:** compare prefill, decode, TTFT, peak memory, bandwidth, expert-cache misses, concurrent-session capacity and successful-task latency. Do not report “25% pruning” as “25% faster.”

## 5. Is CodeSec a useful specialization?

The word CodeSec suggests code security, but the exact Mubit training/calibration recipe could not be verified.

A relevant public research resource is [CodeSec-Pairs](https://huggingface.co/datasets/haaao821/CodeSec-Pairs), associated with [Interpreting and Steering for Safe and Correct Code Generation](https://arxiv.org/abs/2608.30025) and its [DuoSteer source repository](https://github.com/Ziyu-Yao-NLP-Lab/DuoSteer-Safe-Correct-Code-Gen).

CodeSec-Pairs contains 9,342 matched safe/vulnerable Python code pairs labeled using CodeQL. It covers five categories:
- CWE-022: path traversal;
- CWE-079: cross-site scripting;
- CWE-094: code injection;
- CWE-295: improper certificate validation;
- CWE-502: unsafe deserialization.

It includes intra-prompt pairs and cross-prompt pairs. Intra-prompt pairs compare safe and vulnerable outputs from the same benign task prompt. Cross-prompt pairs compare benign outputs with outputs generated from a vulnerability-eliciting prompt.

The associated DuoSteer paper studies how safe-vs-vulnerable behavior appears in model layers and attention heads, then applies inference-time steering to encourage safer and functionally correct code. It reports an average 26.9% reduction in vulnerability rate and a 7.5% increase in functional correctness over its five CWE categories, with a replication on Qwen-2.5-Coder-7B-Instruct.

**Do not assume Mubit used CodeSec-Pairs or DuoSteer.** These are relevant research we can test independently.

A security-oriented pruning profile could retain experts useful for secure code generation, defensive code review, vulnerability explanation and remediation, while reducing experts with little contribution to those workloads. But it could regress general coding, tool use or other task families.

Use balanced calibration:
- general coding and code completion;
- defensive secure-code generation;
- code review and vulnerability remediation;
- static-analysis findings and fixed code;
- test generation and repository-level repair;
- tool calling and multi-turn coding agents;
- math/reasoning and general instruction following.

Report per-CWE performance, not only an aggregate CodeSec score.

## 6. Newer methods to compare against REAP

Current LLM Compressor documentation describes several relevant options:

| Method | Simple explanation | Why it matters |
|---|---|---|
| REAP | Score each expert using router weight × output activation norm | Strong first-order baseline |
| HOPE | Consider pairwise expert interactions when choosing removals | Two individually modest experts may be important as a cooperating pair |
| RAZOR | Estimate deletion damage including router replacement and gate renormalization | Models what happens after deletion more directly |
| AIMER | Rank experts using weights without calibration data | Low-cost baseline when calibration is difficult |
| Frequency pruning | Remove experts selected least often | Simple baseline, but can delete rare specialists |
| EAN / mean activation norm | Remove experts with low output magnitude | Baseline that ignores gate weighting |

### HOPE

[Higher-order pruning of experts in mixture-of-experts language models](https://arxiv.org/abs/2609.18916) extends REAP by considering pairwise expert co-contributions.

Think of it this way: two experts may each look individually replaceable, but the two may work together on important tasks. HOPE records an interaction matrix and avoids deleting combinations that contribute strongly together.

The paper reports that HOPE's advantage is most visible at higher pruning rates and on challenging agentic/coding workloads. It reports better results than REAP in its 50%-pruning comparisons.

### RAZOR

RAZOR scores the damage caused by actually deleting an expert and allowing the router to refill that top-k slot with another expert. Removal changes the candidate set and therefore changes normalized gate weights and the replacement expert.

It is worth comparing when pruning a model that retains a fixed top-k count, as Qwen4 does.

### Why this matters for CodeSec

A CodeSec calibration set may be narrow. HOPE can help protect cooperative expert groups, while RAZOR can account for replacement behavior. Compare all three on the same Qwen4 base and calibration split instead of assuming REAP is optimal.

## 7. Further ideas for llm.asm

### 7.1 Workload-weighted, domain-aware pruning

Capture expert saliency separately for:
- general instruction following;
- coding;
- code security;
- tool use/agents;
- mathematics/reasoning;
- long-context retrieval.

Then derive importance scores based on the real deployment workload. A coding-oriented local agent could assign more weight to code generation, repository repair and secure-code tasks without discarding general language ability.

This is a research extension, not a proven improvement. Compare global REAP, domain-only REAP and workload-weighted REAP.

### 7.2 Interaction-aware domain pruning

Combine domain-specific calibration with HOPE's pairwise interaction matrix:
1. Capture per-domain router and expert outputs.
2. Calculate REAP saliency and pairwise interactions per layer.
3. Define domain-specific minimum quality/coverage constraints.
4. Select the prune-set under a fixed memory budget.
5. Evaluate every task domain, including out-of-domain regression.

This may produce a more robust CodeSec specialist than pruning the lowest global-saliency 25%.

### 7.3 Multiple expert profiles

Consider separate artifacts:
- general-purpose checkpoint;
- CodeSec-oriented checkpoint;
- coding-agent checkpoint;
- low-memory universal checkpoint.

Select a profile at the request boundary based on task type and quality requirements. Do not hot-swap expert sets inside a request unless the cache, router and weight-residency contracts explicitly support it.

### 7.4 Pruning plus quantization

REAP can be composed with quantization. Test:
| Configuration | Purpose |
|---|---|
| Unpruned BF16 | Quality reference |
| REAP 25% BF16 | Isolate pruning impact |
| Unpruned quantized | Isolate quantization impact |
| REAP 25% + same quantization | Measure combined effect |
| HOPE 25% + same quantization | Test interaction-aware pruning |
| RAZOR 25% + same quantization | Test deletion-aware pruning |

Compare at equal resident-memory budgets, not just equal nominal bit widths.

The existing Radiance IQ4.3R-RCO work is relevant: sensitivity-aware mixed-bit allocation could assign more precision to surviving experts that matter most and less precision to robust components.

### 7.5 Pruning and adapter alignment

Pruning changes the target model. The effective model identity must include:
- original base model hash;
- exact pruned expert indices per layer;
- router weights and updated expert count;
- calibration dataset hash and scoring configuration;
- quantization recipe and artifact hashes;
- any LoRA/loop adapter trained on top.

A loop adapter or DFlash2 drafter trained against the original unpruned model is not automatically aligned to the pruned target. Revalidate it or train a new target-specific artifact after pruning.

### 7.6 Pruning and adaptive inference

Pruning may free memory for:
- a larger KV cache;
- an additional draft model;
- longer context;
- more concurrent requests;
- higher-precision weights on remaining experts.

The adaptive controller should select an artifact based on task quality, memory budget and throughput—not assume the smallest checkpoint is always best.

## 8. Caveats and evidence limits

1. REAP quality depends on representative calibration. A narrow CodeSec corpus can create an overly specialized expert pool.
2. Low activation magnitude does not prove an expert is useless on unseen tasks.
3. PPL/KL preservation is not a substitute for code correctness, security and agentic task success.
4. A domain-specific model can improve its target domain while regressing elsewhere.
5. Physical pruning reduces model storage but does not necessarily reduce experts activated per token.
6. A 25% expert-pruning ratio is not a 25% whole-model size or latency reduction.
7. Quantization and pruning interact; compare at equal memory and quality budgets.
8. The Mubit card's exact base revision, calibration corpus, checkpoint structure, license and benchmark claims remain unverified until its card or artifact manifest can be inspected.

## 9. Recommended atomic tasks

These extend the existing QX pruning/quantization group. All begin as todo.

| ID | Task | Acceptance evidence |
|---|---|---|
| QX-09 | Retrieve and audit the exact Mubit model card, config, file manifest and revision | Immutable source hashes; expert count, base, dataset, license and changed tensors verified |
| QX-10 | Reproduce baseline REAP on a supported MoE reference before targeting Qwen4 | Pinned code commit, calibration manifest and repeatable pruning report |
| QX-11 | Add domain-stratified calibration and per-task saliency reports | Per-layer/per-domain expert scores and domain coverage report |
| QX-12 | Compare REAP, HOPE and RAZOR at matched 25% sparsity | Held-out task quality, memory, router replacement and end-to-end performance |
| QX-13 | Evaluate CodeSec-Pairs and defensive code-security task mix | CWE-specific vulnerability rate, functional correctness and regression report |
| QX-14 | Compare global, domain-weighted and separate CodeSec expert profiles | Same storage budget; security and general quality Pareto curves |
| QX-15 | Combine expert pruning with RCO-style mixed-bit quantization | Equal-memory comparison with isolated pruning/quant baselines |
| QX-16 | Evaluate pruned target + loop adapter and pruned target + DFlash2 | Exact target compatibility, cache/rollback correctness and committed tok/s |
| QX-17 | Evaluate memory savings against usable KV/context/worker headroom | Measured memory, context, concurrency, TTFT and decode report |

All tasks are proposals until acceptance evidence is recorded. Do not mark them complete based on the model name or published REAP paper.

## 10. Recommended order

1. Retrieve and inspect the exact Mubit artifact and config; do not make a runtime compatibility assumption from the title.
2. Reproduce official REAP on a smaller MoE reference model.
3. Test Qwen4 with representative general + coding + code-security + tool-use calibration.
4. Compare REAP against HOPE and RAZOR at 25% per-layer sparsity.
5. Inspect expert usage and interaction patterns per Qwen4 layer; preserve rare specialists and important cooperating pairs.
6. Evaluate CodeSec and general tasks separately.
7. Combine pruning with sensitivity-aware quantization after individual baselines pass.
8. Revalidate or retrain loop adapters and speculative drafters against the pruned effective target.
9. Measure whether freed memory yields more context, concurrency or speed on the 5060 Ti and dual-V100 systems.

## 11. Primary references

- [Mubit CodeSec-REAP model listing](https://huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-CodeSec-REAP-25pct) — model card not retrievable during this review; inspect before claiming its exact setup.
- [REAP paper (ICLR 2026)](https://arxiv.org/abs/2510.13999).
- [Cerebras REAP source and calibration recipe](https://github.com/CerebrasResearch/reap).
- [LLM Compressor algorithm guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/steps/choosing-algo/).
- [HOPE: Higher-order pruning of experts in MoE models](https://arxiv.org/abs/2609.18916).
- [RAZOR and REAP implementation docs](https://docs.vllm.ai/projects/llm-compressor/en/latest/steps/choosing-algo/).
- [Laying Off Experts: Domain-Conditioned Pruning](https://arxiv.org/abs/2612.01722).
- [CodeSec-Pairs dataset](https://huggingface.co/datasets/haaao821/CodeSec-Pairs).
- [DuoSteer paper](https://arxiv.org/abs/2608.30025).
- [DuoSteer source](https://github.com/Ziyu-Yao-NLP-Lab/DuoSteer-Safe-Correct-Code-Gen).
- [Qwen4 official model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## 12. Related repository research

- [Radiance RCO quantization and Halofx looping adapter review](2026-12-qwen4-rco-quantization-and-loop-adapter-review.md).
- [Joint reasoning and throughput research program](2026-12-joint-reasoning-throughput-research-program.md).
- [Atomic task register](../planning/2026-12-atomic-task-register.md).
