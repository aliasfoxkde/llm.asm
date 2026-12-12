# Domain-specialized LoRA portfolios and logical routing

**Snapshot:** 2026-12-05  
**Status:** Research synthesis and proposed llm.asm direction; no runtime behavior is claimed implemented.  
**Primary target:** Qwen4-35B-A3B, with architecture-neutral adapter contracts where possible.

## Executive decision

Do not create a separate full model deployment for every task domain by default. Use one resident base model per architecture/runtime profile, a versioned library of small adapters, and a logical router that selects the appropriate adapter profile for each request.

The preferred progression is:

1. **One base + one adapter per request.** Start with request-boundary selection and a general/base fallback. This is the simplest way to add focused behavior without duplicating the full checkpoint.
2. **One combined adapter for frequent, compatible capabilities.** Test training a single multi-domain adapter and offline composition of independently trained adapters. Keep the specialist originals.
3. **Task decomposition for genuinely mixed work.** Let the agent/router split a request into focused subtasks and select the appropriate adapter for each subrequest.
4. **Per-token adapter routing only as a later research stage.** MoLoRA and LD-MoLE show how a learned mixture of adapters can handle mixed expertise within one sequence, but introduce new routing and kernel costs.

Keep separate base checkpoints only where the base itself changes materially, such as a different architecture, a deliberately pruned expert topology, or a distinct quantization/performance tier. A domain LoRA should not require another full deployment.

The optimization objective is not simply a higher benchmark score. It is greater domain task success and fewer retries/tool rounds, with negligible additional inference cost and no unacceptable general-capability regression.

## 1. What can be reused immediately

### 1.1 Official Qwen4 fine-tuning recipe

The Hugging Face Qwen4 launch guide includes a Qwen4-35B-A3B cyber-defense adapter recipe using TRL's AsyncGRPOTrainer. The example samples multiple responses with vLLM, scores triage labels and evidence citations, and updates a LoRA adapter from relative group rewards. It recommends comparing the base and saved adapters on held-out incidents.

The same page reports 4/12 held-out CyberDefense Bench tasks for the base, 6/12 for update 50, and 3/12 for update 100. This is useful evidence for the *workflow*, not proof that later training is always better: the intermediate checkpoint beat the final checkpoint on the small sample. Checkpoint selection must be evaluation-driven, and the 12-task pilot is too small to establish broad superiority.

Source: [Hugging Face Qwen4 training guide](https://huggingface.co/blog/qwen4#reinforcement-learning-of-qwen-4-for-cyber-defense-with-trl), published 2026-12-04.

### 1.2 Qwen4 multilingual-fix LoRA

[LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) is a particularly useful artifact to inspect first because it is a small adapter explicitly based on Qwen4-35B-A3B, with both PEFT and llama.cpp GGUF adapter formats.

The v2.0 card describes a 13.85 MiB, rank-29 update restricted to the output/unembedding weight. It targets multilingual script leakage across 29 language/script groups and claims no training, no additional latency, and preservation of English/code and Simplified Chinese. The card includes paired held-out evaluations and general-capability checks. Its reported general metrics are close to stock: MMLU changes from 79.0% to 78.7%, GSM8K from 98.0% to 97.3%, and MMLU-Pro from 82.4% to 84.8%; the card marks these differences as statistically non-significant. It reports a +0.17% general PPL change and improved Korean PPL.

This is an excellent low-cost candidate for a reproducibility spike, not a result to accept uncritically. Re-run the card's language-specific tests, verify the exact base and file hashes, inspect the output-layer math, and measure latency with the actual llm.asm target. The card says the adapter can be stacked with other GGUF LoRAs in llama.cpp; verify the exact stack semantics and order before depending on that behavior.

Published v2.0 SHA-256 values:
- GGUF: 24b97ad970aaa15f5736aa349021e3624cbed29238d4c68760d5e5783bf80759
- PEFT safetensors: 824ba665a3c7470a0c63883e09f7917367c74f56c43fa4c3d44d076cd72aa32e

Source: [Qwen4 multilingual-fix model card](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA).

### 1.3 Public Qwen4 loop adapters are a separate adapter class

Two reviewed looped adapters are valuable, but should not be mistaken for ordinary task/domain LoRAs:

- [halofx/Qwen4-35B-A3B-Looping-Adapter](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter) is a small recurrent sidecar with learned cross-pass state/mixers and a custom vLLM integration. The existing [RCO and loop-adapter review](2026-12-qwen4-rco-quantization-and-loop-adapter-review.md) documents its topology, state ownership and pilot results.
- [SargeDev/Qwen4-35B-A3B-Looped-2X-adapter](https://huggingface.co/SargeDev/Qwen4-35B-A3B-Looped-2X-adapter) reports an Apache-2.0 109 MB adapter with rank-16 updates across a repeated core (layers 20–29), cross-pass mixers and coda updates. It requires a dedicated looped-Qwen4 plugin and a two-pass runtime configuration. Its card identifies Qwen4-35B-A3B as the base and credits loop math from the public Looped-Qwen3.8-Flash-Next work.

These adapters change the model's forward/state graph, not merely its domain behavior. They need loop-sidecar manifests and pass-specific GDN/QSA cache/state validation. Do not stack them as if they were interchangeable with a normal PEFT LoRA.

### 1.4 Other public artifacts are not automatically compatible

A repository name is not a base-model identity. For example, the Hugging Face listing named tkan/qwen4 describes an adapter trained on Qwen/Qwen3-4B-Instruct-2507, not Qwen4-35B-A3B. It is not a drop-in Qwen4 adapter. This is a useful negative result: HF search should inspect the actual model card's base_model field and training example, not rely on repository slugs or tags.

The Mubit CodeSec-REAP checkpoint is a structurally pruned full base, not a LoRA. The Radiance IQ4.3R-RCO listing is a custom quantized deployment bundle, not a PEFT adapter. They belong in the base-transformation track (QX), with adapter compatibility tested after the exact artifact is frozen.

## 2. Adapter portfolio architecture

### 2.1 Shared-base serving

The simplest architecture is:

Request → one base model + one selected adapter profile (or no adapter) → response and telemetry.

A learned router is not a prerequisite. First compare the base against one jointly trained multi-domain adapter and any validated offline merged adapter. Add a specialist portfolio only when the domain lift justifies the added artifacts and execution complexity. Public-facing aliases can expose explicit profiles such as general, code, security, math or multilingual without requiring a full checkpoint process per alias.

The base weights remain resident. An adapter manager may hold a bounded library/cache of immutable adapter artifacts, but no automatic classifier is required for the first prototype. A profile is part of the effective model identity: base revision, tokenizer/template, adapter IDs/hashes, scales/order, quantization/pruning profile, recurrence profile and any policy revision must be recorded in request and cache metadata.

### 2.2 Adapter categories

Keep adapter purpose explicit rather than growing an unstructured collection:

| Category | Examples | Primary role |
|---|---|---|
| Domain specialist | Code, defensive security, mathematics, SQL, multilingual | Improve correctness in a defined technical domain |
| Workflow/capability | Tool use, structured output, repository editing, citation discipline | Improve a reusable behavior across multiple domains |
| Recurrent/compute sidecar | Looped Qwen4 adapters | Change effective depth and recurrent state behavior |
| Output/behavior correction | Targeted unembedding or format corrections | Correct a narrow, measurable output pathology |
| Drafter/speculator adapter | Target-aligned draft features/heads | Improve proposal quality for one effective target |

Do not confuse the base MoE router, which chooses the model's native experts, with the adapter router, which chooses task specialization. They are different decisions and should have separate telemetry.

### 2.3 Optional request-boundary routing

Do not start with an expensive model-based router. The progression is:

1. No router: base-only or one jointly trained adapter, selected through an explicit configuration/alias.
2. Shadow routing: evaluate deterministic rules and a small classifier without changing inference behavior.
3. Request-boundary routing: enable only if routing beats the no-router/explicit-alias baseline on held-out successful-task time after classification, fallback and cache costs.
4. Specialist portfolio: enable only for domains where the specialist gain outweighs adapter residency, switching and operational overhead.

A route decision, when used, should be a typed record containing selected profile, confidence, reason code, fallback status and policy version. Keep raw prompts out of telemetry by default. Select at request boundaries; do not switch adapters midway through a generation.

For mixed-capability tasks, test outer-agent decomposition into independently verifiable subrequests before in-generation adapter composition. Each subrequest may use a different adapter while sharing one resident base. Only compose multiple adapters in one generation after a specific pairing passes compatibility and quality tests.

If shadow routing does not improve quality-constrained successful-task cost, do not ship the automatic router. A no-router joint adapter is a valid and potentially preferable final architecture.

### 2.4 Combined LoRA: two different approaches

Do not use “combined LoRA” as an ambiguous label. It can mean:

1. **One multi-task adapter trained jointly.** Train a single LoRA on a balanced, multi-domain dataset with explicit domain sampling and held-out evaluation. This is attractive when domains overlap and the same behavior is useful on most requests.
2. **Several existing adapters composed or merged.** PEFT supports weighted composition and methods including concatenation, linear/SVD variants, TIES and DARE/TIES. TIES addresses sign conflicts and redundant parameter updates; DARE randomly drops and rescales task-weight updates before a merge. Preserve each source adapter and record the merge weights, rank and exact method.

A concatenated or weighted composition may raise effective rank and kernel cost. An offline merged adapter can reduce per-request selection complexity, but is not automatically smaller or faster. Measure the merged rank, resulting parameter count, launch count, decode overhead and task interference. Prefer composition over a fresh full-model fine-tune when it works, but do not assume independently trained adapters combine cleanly.

### 2.5 Per-token adapter mixtures are a later stage

Relevant prior art:

- **LoraHub** explores few-shot dynamic composition of existing LoRAs for unseen tasks without additional gradient training.
- **MoLoRA** (ICML 2026) routes individual tokens to specialist adapters using a learned gate. Its motivation is mixed-capability sequences that cannot be handled cleanly by one sequence-level adapter.
- **LD-MoLE** (ICLR 2026) learns token- and layer-dependent adapter allocation, including the number of active adapters.
- **vLLM multi-LoRA** demonstrates per-request adapter selection and dynamic adapter loading. Its current documentation warns that runtime adapter updates have security implications and should only be used in a trusted environment.

These are prior-art and implementation references, not instructions to port a large serving stack. First benchmark the simpler request-level router. If mixed requests remain a measured failure mode, prototype token-level routing on a small reference model and quantify router compute, adapter gather, kernel fusion, rank and memory costs before considering the Qwen4 target.

## 3. Domain-specific training strategy

Do not create one adapter for every label or benchmark. Select a small initial portfolio based on actual workload frequency, failure cost and dataset availability. Candidate domains include:

- software engineering and repository work (Rust, Python, C/C++, NASM/PTX, build/test/debug);
- defensive code security and vulnerability triage;
- mathematics, formal reasoning and verification;
- tool use, function calling and agent recovery;
- structured technical writing, research synthesis and citation discipline.

Keep domain and workflow behavior distinct where useful. For example, a code-security adapter may improve security-specific analysis, while a tool-use adapter may improve reliable repository operations across code, docs and infrastructure.

Use the least expensive training method likely to solve the observed failure:
1. Reuse and verify an existing public adapter.
2. SFT/QLoRA for a clear output or skill gap with high-quality demonstrations.
3. Preference optimization when ranking better/worse completions matters.
4. GRPO or another verifiable reward method when outcomes have reliable programmatic or human scoring.

Use task-specific held-out splits and retain a general-capability regression suite. Deduplicate against training corpora and avoid evaluating on examples used to create synthetic training data. Record exact data provenance and license. Keep checkpoint selection independent from training reward; the Qwen4 HF cyber-defense example shows why an intermediate checkpoint may outperform the final one on held-out tasks.

## 4. Quantization, pruning and recurrence interactions

The same adapter may behave differently on BF16, quantized, pruned or looped targets. Treat each effective target as a distinct compatibility profile.

Required ablations, when supported:
- BF16 base + adapter;
- quantized base + adapter;
- adapter merged into base, then quantized;
- REAP-pruned base + adapter;
- prune first, then train a compensating adapter;
- pruned + quantized base + adapter;
- looped target + domain adapter;
- adapter-specialized target + target-aligned drafter.

Do not assume an adapter trained against the 256-expert Qwen4 base can be loaded against a 192-expert pruned base. Dense-layer adapters may retain matching shapes, but expert-targeted adapters can have incompatible tensor layouts or semantics. The exact module map and tensor shapes decide compatibility. Likewise, Radiance's .rad file is not a PEFT/llama.cpp artifact just because its base model is Qwen4.

Quantization order matters. Compare adapter-on-quantized-base against merge-then-quantize and any available quantization-aware adapter training. Preserve a high-precision reference to measure drift. A model that is both pruned and quantized needs a joint quality and task evaluation, not two independently claimed gains added together.

For speculation, the drafter must be trained or validated against the *effective target*: base revision + adapter composition + quantization + prune profile + loop depth + tokenizer. Extend the existing X target manifest rather than creating a second independent contract.


## 4A. Shared drafter strategy across LoRA profiles

A LoRA changes the target distribution, so a drafter trained only against the base may have lower acceptance on an adapted target. That does **not** mean every LoRA needs its own drafter.

Use this order:
1. Base-trained shared drafter on the base and each selected adapter target.
2. Measure acceptance by adapter/profile and position, plus total proposal, target-verification, synchronization and cache cost.
3. If a material profile-specific drop exists, train one shared drafter conditioned on adapter/profile identity.
4. Only then test a small profile-specific draft head/LoRA update.
5. Use separate full drafters only when a high-volume profile proves that the extra memory/load/maintenance cost is worthwhile.
6. Retain n-gram/prompt-lookup and target-only arms; speculation can be disabled for profiles where it loses.

The new X-15..X-19 tasks own this work. Adapter profile identity is part of the effective-target/drafter manifest. Do not create a second speculative-decoding plan or weaken exact target verification.

## 5. Runtime and cache invariants

- One base model instance per active architecture/profile by default; domain aliases map to adapter profiles.
- Adapter artifacts are immutable, hash-pinned and allow-listed. Never load arbitrary untrusted adapter paths from a request.
- Adapter load, eviction and switching must not corrupt an in-flight generation. Start with adapter selection before prefill/generation.
- Cache identity includes base and adapter identities. A KV/prefix computed under one adapter must not be reused under a different adapter unless equivalence is proven.
- Changing adapter on a continuing conversation requires a compatible cache branch or re-prefill of the relevant history. Do not silently reinterpret old KV under a new effective model.
- Keep a general/base fallback for low confidence, incompatible adapter metadata, router errors or load failure.
- Preserve the original prompt and make route decisions auditable without default raw-prompt logging.
- Do not sacrifice deterministic target verification in speculative decoding.

## 6. Benchmark and acceptance protocol

Compare the following matched arms for each selected domain:

| Arm | Description |
|---|---|
| B0 | Unadapted base |
| B1 | Best existing public adapter |
| B2 | One newly trained domain adapter |
| B3 | One joint multi-domain adapter |
| B4 | Two or more specialists with request-level selection |
| B5 | Validated offline merge or runtime composition |
| B6 | Learned router; include classifier-only and confidence-fallback ablations |
| B7 | Per-token routing prototype, only if B4/B5 show an unmet mixed-task need |

Measure:
- domain task success, exact correctness, pass@1/pass@k where relevant, tool-call correctness, citation/evidence accuracy and recovery rate;
- general capability and out-of-domain regression;
- successful task time including retries and tool calls;
- prefill/TTFT, decode committed tok/s, p50/p95 inter-token latency;
- adapter selection time, cache hit/miss, load/eviction cost, adapter memory and kernel launch overhead;
- GPU/CPU memory, context limits, energy and thermal behavior;
- router accuracy/calibration, route confusion, false specialist selection and fallback rate.

The primary outcome is quality-constrained successful tasks per unit time. Set acceptable quality margins and latency budgets before the held-out evaluation. A candidate is useful when it improves a target domain without an unacceptable regression elsewhere and incurs no material end-to-end cost. A small adapter's file size alone is not evidence of zero inference overhead.

## 7. Reuse-first Hugging Face audit protocol

For every public model, adapter, dataset, recipe or codebase, capture:

1. repository ID and immutable commit/revision;
2. file paths and SHA-256 for the actual artifact;
3. exact base model revision and tokenizer/chat template;
4. architecture and module/target-layer compatibility;
5. adapter type, rank, alpha/scale, dtype, target modules and MoE layout;
6. training method, datasets, split and evaluation protocol;
7. license of code, weights and datasets, attribution and usage constraints;
8. runtime requirements, custom plugins and hardware;
9. independently reproduced metrics and remaining uncertainty;
10. decision: reuse as-is, adapt, reproduce conceptually, defer or reject.

Reuse means lawful reuse under the artifact's actual license and terms. Do not copy code, weights or datasets merely because they are downloadable. Preserve attribution and license notices. If the base model, license, dataset provenance or artifact lineage is missing, quarantine the candidate until resolved.

Prefer public adapters and reusable recipes before training from scratch. Prefer conceptual reimplementation when code is incompatible with the NASM/PTX architecture or carries undesirable dependencies. Keep external runtime frameworks as references unless they deliver a measured benefit and are explicitly approved as dependencies.

## 8. Primary references

- [Hugging Face Qwen4 blog and TRL cyber-defense recipe](https://huggingface.co/blog/qwen4) — official Qwen4 domain-adapter workflow and checkpoint comparison.
- [LPFchan Qwen4 multilingual-fix adapter](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) — small Qwen4 PEFT and GGUF LoRA candidate.
- [SargeDev Qwen4 Looped-2X adapter](https://huggingface.co/SargeDev/Qwen4-35B-A3B-Looped-2X-adapter) — recurrent sidecar and LoRA within a loop architecture.
- [Halofx Qwen4 Looping Adapter](https://huggingface.co/halofx/Qwen4-35B-A3B-Looping-Adapter) — complementary loop topology; see the existing review.
- [PEFT model merging](https://huggingface.co/docs/peft/en/developer_guides/model_merging) — linear/SVD, TIES and DARE composition.
- [PEFT LoRA reference](https://huggingface.co/docs/peft/en/package_reference/lora) — adapter training, loading and merging.
- [Transformers PEFT integration](https://huggingface.co/docs/transformers/en/peft) — attach, train, save and switch adapters on a frozen base; adapter-only checkpoints and tensor-parallel considerations.
- [Transformers QLoRA fine-tuning guide](https://huggingface.co/docs/transformers/quantization/finetune) — quantized-base adapter training, with explicit backend trainability requirements.
- [Official Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) — the exact base architecture and native artifact lineage to pin.
- [vLLM LoRA serving](https://docs.vllm.ai/en/latest/features/lora/) — per-request adapters and runtime-loading design.
- [LoraHub](https://arxiv.org/abs/2307.13269) and [official code](https://github.com/sail-sg/lorahub) — few-shot dynamic adapter composition.
- [MoLoRA, ICML 2026](https://proceedings.mlr.press/v306/shah26d.html) — per-token composition of domain specialists.
- [LD-MoLE, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6a39cf3b666f8bdb2223f253981f3869-Abstract-Conference.html) — adaptive token/layer LoRA expert routing.
- [Instance-level dynamic LoRA composition](https://aclanthology.org/2024.findings-emnlp.326/) — selects and weights multiple adapters per input instance.

## 9. Relationship to the existing llm.asm plan

- S-09/S-10 are the existing Pi-LoRA/request-boundary adapter-selection pilot for the agent/harness path. AD generalizes that selection seam into a multi-domain portfolio and logical profile router; it must reuse or extend S-10 rather than duplicate adapter-loading plumbing. I-08/I-09 cover harness/task specialization against recurrent targets. X-01..X-14 remain the separate target-aligned drafter/speculation program.
- I-08/I-09 remain the harness/loop adapter lineage tasks. Their effective-target output must record any domain adapter composition.
- X-01..X-14 remain authoritative for target-aligned drafters. Extend their manifests with adapter profile IDs/hashes; do not duplicate the drafter experiments.
- QX-09..QX-17 remain authoritative for REAP, quantization, and pruning. AD tasks test adapter compatibility and compensation against those target variants.
- AIC tasks should consume the adapter route as one request-level policy decision alongside model, loop depth, representation and drafter selection.
- Existing R1–R37 remain unchanged. All AD tasks start as todo; none is evidence of runtime support.
