# Adapter portfolio and logical routing plan

**Plan date:** 2026-12-05  
**Branch:** research/adapter-aligned-speculation-engram  
**Status:** Proposed; documentation and research plan only.  
**Research basis:** [Domain-specialized LoRA portfolios and logical routing](../research/2026-12-domain-specialized-lora-routing.md).

## 1. Decision

Use a **shared base model plus a versioned adapter portfolio and logical request router** as the default specialization architecture. Do not deploy a separate full Qwen4 checkpoint for every domain unless experiments show that an adapter cannot meet the quality target or that a transformed base is materially better.

The logical router maps a request to an adapter profile. A public model alias can identify that profile, while the runtime keeps one base checkpoint resident. This is a control-plane decision, not a separate model deployment.

Different model families such as Qwen4 and LFM2.5 remain separate architecture/base choices. Different quantized or pruned Qwen4 bases may also be distinct base artifacts. Domain-specific behavior on one base should normally remain an adapter.

## 2. Target architecture

Request → deterministic exact-operation bypass → domain/workflow router → compatibility and confidence policy → adapter profile → shared base executor → verifier/response.

The router decision, if enabled at all, is produced before prefill and generation. Start with explicit caller-selected logical profiles; add a cheap automatic router only after shadow evaluation shows it improves successful-task cost. The profile may be:
- the base model with no adapter;
- one specialist adapter;
- one previously validated composed/merged adapter;
- a recurrent loop sidecar plus compatible task adapter, only after I-series state tests pass.

Keep the router independent of the model executor. It should return a typed decision record with profile ID, base ID, adapter IDs and scales, confidence, reason code, fallback state and policy version.

## 3. Routing policy

### Stage 1 — deterministic and request-level routing

1. Route exact arithmetic, schemas, cache lookups and other proven operations through OpenCodifier when the operation is deterministic and supported.
2. Classify the remaining request across a small number of workload domains.
3. Choose one matching adapter only when the classifier is sufficiently confident and the adapter is compatible with the active base.
4. Use the general/base profile when confidence is low, the input is genuinely mixed, metadata is missing or any route/load check fails.
5. Log decision metadata and outcome metrics without recording raw prompts by default.

Begin with no router or explicit alias selection. Then compare deterministic rules and a small supervised classifier. Do not add a separate LLM router. A learned router must beat the no-router and rule baselines on held-out route accuracy, calibration and end-to-end task cost.

### Stage 2 — mixed tasks

For a request that needs code plus mathematics, or research plus implementation, prefer splitting it into subrequests with explicit intermediate artifacts and verification. Each subrequest may use a different adapter while using the same resident base.

Only compose multiple adapters inside one generation if the pairing has been evaluated. Store the selected adapters, ordering and scales in the profile identity. Never assume independent LoRAs are additive in capability.

### Stage 3 — learned adapter mixtures

After request-level routing is validated, compare:
- joint multi-domain training;
- PEFT weighted composition and concatenation;
- SVD rank compression;
- TIES and DARE/TIES merge methods;
- LoraHub-style few-shot composition;
- MoLoRA/LD-MoLE-style per-token or per-layer gating.

Per-token routing is a research option, not the first implementation. It must demonstrate net end-to-end benefit after router compute, adapter gather and kernel costs.

## 4. Adapter portfolio

Start with a small portfolio selected from observed workload and failure data. Candidate families:
- software engineering and repository work;
- defensive code security;
- mathematics/formal reasoning;
- tool use and structured outputs;
- multilingual/output corrections.

Maintain a general fallback and retain each specialist independently even when producing a combined adapter. Avoid one adapter per benchmark or per narrow prompt category.

Before training, inventory current HF artifacts. The Qwen4 multilingual-fix LoRA is a near-term low-cost reproduction candidate; the official Qwen4 TRL cyber-defense recipe is a useful domain-training reference; public looped adapters are separate recurrence sidecars and must use the I-series state contract.

## 5. Artifact and compatibility contract

Each adapter manifest must pin:

| Field group | Required fields |
|---|---|
| Lineage | adapter ID, repository, immutable revision, file hashes, license, attribution |
| Base | base model ID/revision/hash, architecture, tokenizer and chat-template hashes |
| Structure | PEFT method, rank, alpha/scale, dtype, target module names, layer map, tensor shapes |
| MoE | expert count, 2D/3D/fused layout, expert targeting, router/shared-expert changes |
| Effective target | quantization, pruning, loop depth/sidecar, merged-adapter identity and order |
| Training | method, dataset IDs/revisions/hashes/licenses, split, recipe, seed and training checkpoint |
| Evaluation | task suite, base comparison, domain/OOD results, speed/memory metrics and raw evidence |
| Runtime | loader requirements, custom plugin, supported backends, load/unload behavior |

An adapter is compatible only when its exact target tensor map and effective-base lineage are verified. Matching repository names or architecture labels are insufficient.

## 6. Runtime invariants

- The default profile is one base and no adapter or one jointly trained adapter. A specialist portfolio is opt-in until its quality gain exceeds routing and execution cost.

- One active shared base per architecture/profile by default.
- Keep adapter artifacts immutable and allow-listed; no arbitrary request-supplied path loading.
- Begin with request-boundary selection; no mid-generation adapter switching.
- Include base, adapter composition, scale/order, tokenizer, quant/prune and loop identity in cache keys.
- KV produced under one effective target must not be reused under another unless equivalence is proven. A turn that changes adapter must branch/re-prefill the affected context.
- Adapter eviction or load must not mutate an in-flight generation.
- Fallback to the base/general profile on low confidence or incompatibility.
- Keep adapter selection independent from native MoE expert routing.

## 7. Experiment order

| Order | Experiment | Decision |
|---:|---|---|
| 1 | Inventory public Qwen4 adapters, recipes and exact licenses/revisions | Select safe candidates; reject incompatible or unlicensed artifacts |
| 2 | Freeze base, tokenizer and evaluation manifests | Establish a repeatable reference |
| 3 | Reproduce a small public adapter (start with multilingual-fix) on a compatible reference stack | Confirm adapter loading, quality and real runtime cost |
| 4 | Compare base vs one domain adapter vs one joint multi-domain adapter | Decide whether specialists are justified |
| 5 | Build a shadow request router with confidence fallback | Evaluate routing independently from execution |
| 6 | Add shared-base, request-boundary adapter selection | No model reload; correct cache isolation |
| 7 | Compare independent specialists, task decomposition and merged/composed LoRAs | Choose the simplest effective topology |
| 8 | Integrate adapter identity into quant/prune/loop/drafter manifests | Validate the effective-target matrix |
| 9 | Prototype per-token routing only if request-level routing leaves measurable failures | Require net benefit after overhead |

The router and adapter library should not become a dependency of the core execution engine until the contracts and no-adapter fallback work.

## 8. Benchmark gates

Primary metric: quality-constrained successful task completion per unit wall time.

For each target domain, compare base, public adapter, trained specialist, joint multi-domain adapter, selected specialist portfolio, merged/composed adapter and router. Report domain accuracy/pass rate, out-of-domain regression, tool correctness, retries, task completion time, TTFT, committed decode tok/s, p50/p95 ITL, adapter load/switch overhead, memory, energy and route calibration.

Define quality margins and latency budgets before held-out testing. The target is negligible per-token overhead and no full-base reload; an adapter that improves task accuracy but materially increases successful-task time is not automatically a win. A claimed zero-latency adapter must be measured on the actual llm.asm backend.

## 9. Dependencies and ownership

- Qwen4 baseline and manifest: Q-01..Q-07 and P1.
- Existing adapter-selection plumbing: S-09/S-10; AD extends the first Pi-LoRA path rather than creating duplicate loader logic.
- Public adapter and domain portfolio audit: AD-01..AD-05.
- Request-level router and portfolio aliases: AD-06..AD-09, extending the existing S-09/S-10 Pi-LoRA selection seam; adapter residency/cache isolation: AD-10. The router is optional and must beat a no-router/explicit-alias baseline.
- Merging and combined training: AD-11..AD-12.
- Quantization/pruning interactions: AD-13 and QX-01..QX-17.
- Loop adapter interactions: AD-16 and I-15..I-21.
- Per-token routing: AD-15, only after request-level gates.
- Target-aligned speculation: X-01..X-19; compare one shared drafter across adapter profiles before any conditioned or adapter-specific draft component. Extend the effective-target manifest rather than duplicating X tasks.

All AD tasks start todo. R1–R37, S, I, X, A, C, W, PUB and QX plans remain intact. No code, runtime compatibility or performance result is implied by this plan.
