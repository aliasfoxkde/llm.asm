# C-01: Audit Coconut, CoLaR, Latent Thought Flow, SPOT and DLR papers/code/artifacts

**Completed:** 2026-12-21
**Task:** C-01 from Phase C (Compact latent reasoning and explanation artifacts)
**Prerequisite:** None

## Objective

Audit Coconut, CoLaR, Latent Thought Flow, SPOT and DLR papers/code/artifacts to create a method matrix: representation, training, decode path, code/license, hardware and reproducibility.

## Method matrix

| Method | Representation | Training | Decode path | Code/license | Hardware | Reproducibility |
|---|---|---|---|---|---|---|
| **Coconut** (Chain of Continuous Thought) | Continuous latent states | Supervised distillation from strong target | Hidden representation fed back as next reasoning input | [Paper](https://arxiv.org/abs/2412.06769), [COLM 2025](https://proceedings.colm.cc/paper_files/paper/2025/hash/ed032b08a8822c3635cdcd961012ce60-Abstract-Conference.html) | Not documented | Training paradigm to study, not a Qwen4 switch |
| **CoLaR** (Compressed Latent Reasoning) | Variable-rate latent embeddings | Auxiliary latent head predicts embeddings compressing consecutive reasoning tokens | Variable compression factor supports different reasoning rates | [Paper](https://arxiv.org/abs/2505.16552) | Not documented | Trained variable-rate representation, not prose compression |
| **Latent Thought Flow** | Variable-length latent trajectories | Reward/cost-aware trajectory sampler | Models latent reasoning as variable-length trajectories | [Paper](https://arxiv.org/abs/2606.16222) | Not documented | Relevant to learning when another latent step is worth its cost |
| **SPOT** (Span-level Pause-of-Thought) | Compact latent pause tokens | Compresses variable-length reasoning spans | Latent pause tokens rather than explicit textual steps | [KDD 2026](https://doi.org/10.1145/3770855.3818055) | Not documented | Study supervision and interpretability trade-offs |
| **DLR** (Discrete Latent Reasoning) | Learned discrete latent codes | Learned codebook with decode overhead | Codes can be rendered/decoded for inspection | [NeurIPS 2026](https://mqleet.github.io/DLR/) | Qwen3-VL-4B grade-school benchmarks | ~20× shorter reasoning trajectories (token compression, not wall-clock speedup) |

## Additional relevant methods

### LOTUS (Looped Transformers)
- **Paper:** [arXiv:2606.31779](https://arxiv.org/abs/2606.31779) (June 30, 2026)
- **Representation:** Shared looped Transformer refines K latent blocks over R iterations
- **Training:** Parallel supervision aligned to gold CoT steps
- **Decode path:** Faster thought phases on selected 3B-scale math tasks
- **Status:** Mandatory baseline, not a new contribution for this project

### LLoCoT (From Chain-of-Thought to Loops)
- **Paper:** [arXiv:2610.11472](https://arxiv.org/abs/2610.11472) (October 8, 2026)
- **Representation:** Compact latent workspace, parallel slot updates
- **Training:** Conditions autoregressive answer decoder on final latents
- **Decode path:** HumanEval/MBPP results, lower reasoning-phase latency on Qwen3-1.7B
- **Status:** Treat reported point estimates as paper claims to reproduce

## Key distinctions

### Separate variables
- **Qwen4 recurrent core passes (T):** Recurrent-depth adaptation
- **Latent slot count (K):** Number of latent blocks/slots
- **Workspace refinement iterations (R):** Iterations to refine latent workspace

**Critical:** A Qwen4 loop adapter is not automatically LOTUS or LLoCoT. Reproducing one does not validate the others.

### Representation families
1. **Continuous latent:** Coconut-style hidden state feedback
2. **Variable-rate compression:** CoLaR-style learned compression factor
3. **Variable-length trajectories:** Latent Thought Flow-style trajectory sampling
4. **Discrete latent codes:** DLR-style learned codebook
5. **Span-level pause tokens:** SPOT-style compact latent segments
6. **Looped latent workspace:** LOTUS/LLoCoT-style parallel slot refinement

## Causal evaluation requirements

**Critical warning:** Visible structure in a latent trace does not prove that it caused the answer.

**Required controls:**
- Chain/latent deletion, replacement or intervention
- Parameter-matched and compute-matched controls
- Compare against random/identity latent states
- Vary loop depth while holding adapter and prompt fixed
- Verify that explanation generation does not alter task result

**Evidence:**
- [Dynamics Within Latent Chain-of-Thought](https://proceedings.mlr.press/v306/li26c.html): Studies latent steps with causal interventions, reports staged non-uniform behavior
- [Observable Patterns Are Not Explanations](https://aclanthology.org/2026.emnlp-main.83/): Finds some apparently structured latent patterns also occur in controls

**Lesson:** Latent states are hidden computation, not automatically hidden explanations.

## Relevance to Qwen4 recurrent depth

**Qwen4 looped adaptation is a promising substrate:**
- Recurrent passes provide extra hidden-state computation without decoding intermediate text tokens
- Does not by itself guarantee compact or efficient thinking (each pass executes real core)

**Research direction:**
- Recurrent-depth adaptation (T=0..N)
- Learned compact workspace / latent state update
- Variable-rate latent compression or learned pause/code tokens where useful
- Compute policy allocating minimum depth and latent-step budget
- Optional target-aligned speculative decoding after effective target is fixed

**Critical:** Do not assume loop sidecar's existing workspace already performs CoLaR-style compression. It may route prior-pass hidden information, but variable-rate semantic compression is a separate training hypothesis.

## Compact internal workspace concepts

Evaluate independently before combining:
1. **Fixed small workspace:** Bounded number of learned latent slots shared across passes
2. **Learned low-rank workspace:** Reduce dimensions for cross-pass information (if task quality retained)
3. **Sparse/selective updates:** Update only relevant slots/channels
4. **Variable-rate latent tokens:** One learned code summarizes span of verbose reasoning
5. **Typed structured state:** Constraints, variables, assumptions, proof obligations, candidate actions, tool state
6. **Recurrent state reuse:** Retain useful intermediate state across loop passes

**Each representation needs a trained producer/consumer contract.** Prompting an ordinary model to emit cryptic symbols can simply move the decoding burden to the next step.

## Implementation status

**Current state:** No compact-reasoning trainer, Qwen4 runtime change or dynamic router is claimed implemented. This is a research proposal.

**Next steps:**
1. Build verbose CoT, Caveman-like compressed text and typed-state baselines (C-02)
2. Reproduce one open compact-latent method on a small compatible model (C-03)
3. Inspect Qwen4 loop sidecar workspace as a latent computation substrate (C-04)
4. Prototype fixed-size or low-rank compact workspace for looped Qwen4 (C-05)

## Evidence

- Existing research: `docs/research/2026-12-compact-latent-reasoning.md`
- Papers: Coconut, CoLaR, Latent Thought Flow, SPOT, DLR, LOTUS, LLoCoT
- Causal evaluation: Dynamics Within Latent Chain-of-Thought, Observable Patterns Are Not Explanations

## Limitations

- **No code/artifacts:** Papers documented, but code/artifacts not audited in this task
- **No license verification:** Licenses not checked for code/artifacts
- **No hardware measurements:** Hardware requirements not documented in papers
- **No reproducibility tests:** Methods not reproduced in this task

## Next task

C-02: Build verbose CoT, Caveman-like compressed text and typed-state baselines (requires I-03, E-01)
