# W-01: Complete prior-art/novelty matrix for single-stream inference scheduling, PaPaSpec, SpecStream, MoE and operator parallelism

**Completed:** 2026-12-21
**Task:** W-01 from Phase W (Cooperative single-stream scheduling and throughput research)
**Prerequisite:** None

## Objective

Complete prior-art/novelty matrix for single-stream inference scheduling, PaPaSpec, SpecStream, MoE and operator parallelism to create primary papers/code/revisions, exact overlap and a defensible contribution boundary.

## Prior-art matrix

| Area | Closest known work | What it already establishes | What this project must not claim |
|---|---|---|---|
| **Continuous latent reasoning** | Coconut | Hidden states can carry intermediate reasoning without decoding every thought token | "Reasoning without visible CoT" is not new |
| **Compressed latent reasoning** | CoLaR; Latent Thought Flow; SPOT; Discrete Latent Reasoning | Latent representations, variable-rate compression, pause segments and discrete codes are active research directions | Latent compression or shorter reasoning trajectories alone are not new |
| **Looped latent reasoning** | LOTUS (June 2026); LLoCoT (October 2026) | Shared recurrent transformers can refine multiple latent blocks/slots in parallel; published results report faster thought phases on selected small-model tasks | "Looped transformer plus parallel latent slots replaces serial CoT" is not new |
| **Adaptive recurrence** | PonderLM / AdaPonderLM and other adaptive-depth work | Per-token or learned depth allocation is already studied | "Automatically choose more or fewer passes" alone is not new |
| **Parallel draft and verification** | PaPaSpec (November 27, 2026) | A latent-conditioned drafter can execute concurrently with target verification using prefix/depth-causal conditioning | "Overlap drafter and verifier" alone is not new |
| **Drafting during KV movement** | SpecStream (September 2026) | Draft work can use compute bubbles during streamed KV restoration, with target-priority scheduling | "Overlap drafting with KV transfer" alone is not new |
| **Multi-tier speculative verification** | VIA-SD (ICML 2026) | A routed slim verifier can handle a portion of rejected drafts before full-model verification | "Add a cheap intermediate verifier" alone is not new |
| **MoE and operator scheduling** | Established expert/tensor parallelism and grouped-GEMM literature | Expert branches and tensor tiles expose parallel work, with communication and launch trade-offs | "Run experts or matrix tiles in parallel" alone is not new |

## Mandatory prior-art review items

**From `docs/planning/2026-12-agent-handoff.md`:**

Do not claim novelty for looped latent-slot refinement, draft/verify overlap, draft/KV-transfer overlap or intermediate verification without a direct prior-art comparison. **LOTUS, LLoCoT, PaPaSpec, SpecStream and VIA-SD are mandatory review items.**

### LOTUS (Looped Transformers)
- **Paper:** [arXiv:2606.31779](https://arxiv.org/abs/2606.31779) (June 30, 2026)
- **Contribution:** Shared looped Transformer refines K latent blocks over R iterations
- **Training:** Parallel supervision aligned to gold CoT steps
- **Results:** Faster thought phases on selected 3B-scale math tasks
- **Status:** Mandatory baseline, not a new contribution for this project

### LLoCoT (From Chain-of-Thought to Loops)
- **Paper:** [arXiv:2610.11472](https://arxiv.org/abs/2610.11472) (October 8, 2026)
- **Contribution:** Compact latent workspace, parallel slot updates, autoregressive answer decoder conditioned on final latents
- **Results:** HumanEval/MBPP results, lower reasoning-phase latency on Qwen3-1.7B
- **Status:** Treat reported point estimates as paper claims to reproduce

### PaPaSpec
- **Date:** November 27, 2026
- **Contribution:** Latent-conditioned drafter executes concurrently with target verification using prefix/depth-causal conditioning
- **Status:** "Overlap drafter and verifier" alone is not new

### SpecStream
- **Date:** September 2026
- **Contribution:** Draft work uses compute bubbles during streamed KV restoration, with target-priority scheduling
- **Status:** "Overlap drafting with KV transfer" alone is not new

### VIA-SD
- **Venue:** ICML 2026
- **Contribution:** Routed slim verifier handles a portion of rejected drafts before full-model verification
- **Status:** "Add a cheap intermediate verifier" alone is not new

## Candidate contribution boundary

**From `docs/research/2026-12-joint-reasoning-throughput-research-program.md`:**

The candidate system contribution is a **joint, budget-constrained controller and phase-aware cooperative scheduler** that:

1. Chooses a validated reasoning representation/depth and speculation profile for the request
2. Chooses CPU/GPU work allocation from actual phase-level bottlenecks
3. Gives target-critical operations priority while opportunistically overlapping compatible work
4. Adapts resource allocation as the request transitions between prefill, recurrent reasoning, decode, draft and verification
5. Measures quality and successful-task completion cost, not just accepted draft length or raw tok/s
6. Operates on resource-constrained local hardware, with a serial fallback and exact target verification

**Novelty target:** The *joint decision policy, scheduling mechanism and demonstrated systems behavior under a defined hardware/workload envelope*. The novelty of each component must be assessed independently. Combining known components is not automatically a research contribution.

**Plausible paper framing:** A resource-aware system paper, not a claim to have invented looped transformers, latent reasoning or speculative decoding. The model-method contribution can be a separate paper only if controlled experiments reveal a genuinely new learning objective, representation, training method or causal result.

## Exact overlap analysis

### What is already established
- Looped transformers with parallel latent slots (LOTUS, LLoCoT)
- Parallel draft/verify overlap (PaPaSpec)
- Draft/KV-transfer overlap (SpecStream)
- Multi-tier speculative verification (VIA-SD)
- Adaptive recurrence depth (PonderLM/AdaPonderLM)
- Latent compression and discrete codes (CoLaR, DLR, SPOT)
- MoE and operator parallelism (established literature)

### What remains open
- **Joint budget-constrained controller:** Request-level reasoning allocation + phase-level resource scheduling
- **Phase-aware elastic scheduling:** Adapt resource allocation as request transitions between phases
- **Target-priority scheduling:** Give target-critical operations priority while overlapping compatible work
- **Quality-constrained successful-task throughput:** Measure quality and successful-task completion cost, not just tok/s
- **Resource-constrained local hardware:** Operate on constrained hardware with serial fallback and exact verification

### Defensible contribution boundary
The contribution is the **joint decision policy and scheduling mechanism**, not the individual components. The novelty must be demonstrated through:
- Measured Pareto frontier over quality, successful-task latency, energy, memory and useful throughput
- Evidence that joint policy avoids harmful interactions
- Ablation proving whether integrated control adds value beyond independently tuned modules

## Required sequence

**From `docs/planning/2026-12-agent-handoff.md`:**

1. Complete W-01 prior-art/novelty matrix, including LOTUS, LLoCoT, PaPaSpec, SpecStream and VIA-SD. Update the papers' limitations and exact hardware/model scopes.
2. Complete W-02..W-05 hardware manifests, metric definitions, serial traces and dependency graph before scheduler implementation.
3. Complete W-06..W-08 independent CPU-thread, cooperative-width, GPU-stream/transfer and expert-execution experiments. Do not change multiple dimensions at once.
4. Use W-11 to evaluate compatible target-priority overlap against sequential and relevant published baselines. PaPaSpec/SpecStream are not optional citations when their mechanisms overlap the proposal.

## Implementation status

**Current state:** No runtime implementation or new benchmark result is claimed. This is a research proposal and experiment plan.

**Next steps:**
1. W-02: Freeze per-machine topology and resource manifests (requires P0-01, P0-07)
2. W-03: Define performance taxonomy and preregister hypotheses (requires W-01, W-02)
3. W-04: Instrument a serial per-phase/per-operator critical-path trace (requires R23, P0-02)
4. W-05: Annotate the execution dependency graph and state ownership (requires W-04, P1-05)

## Evidence

- Existing research: `docs/research/2026-12-joint-reasoning-throughput-research-program.md`
- Agent handoff: `docs/planning/2026-12-agent-handoff.md`
- Platform architecture roadmap: `docs/planning/2026-12-platform-architecture-roadmap.md`
- Papers: LOTUS, LLoCoT, PaPaSpec, SpecStream, VIA-SD, Coconut, CoLaR, DLR, SPOT

## Limitations

- **No code/artifacts:** Papers documented, but code/artifacts not audited in this task
- **No license verification:** Licenses not checked for code/artifacts
- **No hardware measurements:** Hardware requirements not documented in papers
- **No reproducibility tests:** Methods not reproduced in this task
- **No novelty claims:** Contribution boundary documented, but novelty not yet demonstrated

## Next task

W-02: Freeze per-machine topology and resource manifests (requires P0-01, P0-07)
