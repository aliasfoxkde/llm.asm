# Adapter-aligned speculative decoding and a hybrid draft portfolio

**Snapshot:** 2026-12-05  
**Target:** Qwen4-35B-A3B first; Inkling-2-Mini remains a separate speculative target.  
**Status:** Proposal; no Qwen4 draft checkpoint is claimed implemented or compatible.

## 1. Core thesis

Train the drafter against the **effective deployed target**, not merely the unadapted base. If frozen Qwen4 receives a Pi/OMP/harness LoRA, train the matching drafter against the target after that adapter. If a loop adapter is also used, align the drafter to the exact looped target and T configuration.

Recommended lineage:

Qwen4 base (frozen) → harness/task adapter → loop adapter/config (optional) → deployed target quantization/runtime → target-aligned traces → drafter training → exact target verification.

Apple's [adapter workflow](https://developer.apple.com/apple-intelligence/foundation-models-adapter) is a direct precedent for training a matching draft from the post-adapter target checkpoint. It is a process reference, not an llm.asm runtime dependency.

## 2. Why alignment matters

A generic drafter approximates the base model distribution. A target adapter can alter formatting, tool-call syntax, coding conventions, reasoning behavior, style and response length. This mismatch can reduce draft acceptance.

Capture exact token IDs/positions/masks, target logits/distributions and sampled IDs, needed hidden-state taps, target revision/hash, adapter stack/order/hashes, loop T, quantization, context, sampling, tokenizer/template and provenance. If training on BF16 traces but serving a quantized target, test distribution shift; the deployed target remains authoritative.

## 3. Method portfolio

| Method | Strength | Caveat |
|---|---|---|
| Native MTP | Model-native future-token prediction | Requires matching model/checkpoint/runtime support |
| EAGLE-3 | Feature-conditioned autoregressive continuation and multi-layer feature fusion | Sequential draft work; target feature taps must match |
| DFlash / DFlash2 | Parallel/block proposals; DFlash2 adds local dynamic convolution and predecessor-conditioned selection | Compatible checkpoint/feature contract required |
| DSpark | Markov-style intra-block dependence plus per-position confidence | Different method/checkpoint from DFlash2; confidence must be calibrated |
| XPress | Causal block refinement using fixed Jacobi-style passes | Refinement work can erase gains |
| N-gram / prompt lookup / suffix | Very cheap candidate reuse without draft weights | Workload-specific; low coverage on novel text |
| Medusa-style heads/trees | Parallel candidates and tree verification | More candidates, memory and verifier cost |

Do not combine tensor architectures blindly. Start with runtime-level proposal/refinement/selection interfaces and one common target verifier.

## 4. Adaptive Hybrid Speculative Engine (AHSE)

1. Proposal: DFlash2-style block proposal as primary; optional MTP/EAGLE and n-gram candidates when compatible.
2. Refinement: optional Markov/local-convolution or XPress-like refiner.
3. Selection: deduplicate/rank candidates and build a bounded verification tree.
4. Verification: exact target verification / rejection sampling; confidence only schedules work and never authorizes unverified commits.
5. Scheduling: choose proposer, block length, refinement count and verifier batch from measured context/hardware data.

Build stages: target-only → generic drafter → adapter-aligned drafter → loop+adapter-aligned drafter → method-specific variants → candidate fusion only if an isolated gap remains.

## 5. Draft length: sweep 1–12

Twelve positions is a research target, not a default. Sweep N=1..12 and later consider 16/24. Track acceptance by position, not a single aggregate percentage.

Record drafter, selector/refiner and verifier time; accepted tokens/round; acceptance histogram; synchronization; cache append/rollback; transfer costs; single-stream tok/s; TTFT/end-to-end latency; peak VRAM/RAM; output equivalence and sampling correctness.

Optimize:

E[committed target tokens] / (draft + refine + select + verify + sync + cache/rollback wall time).

Accepted length alone is not a speedup. A long proposal can be slower if its tail rarely survives or proposal/refinement is costly.

## 6. Loop-depth-conditioned drafter

First train/evaluate for one fixed T, e.g. T=2. Then compare separate drafter checkpoints for T=1/2/3 against one multi-depth-conditioned drafter. A shared drafter may receive loop depth and target state features, but test for acceptance interference across depths. Do not change loop depth mid-generation unless the target state/cache contract supports it.

## 7. Acceptance-aware training

Cross-entropy/KL imitation is useful initialization, but speculative decoding is valuable when proposed tokens survive target verification. Investigate Expected Accepted Length (EAL) for greedy decoding and total-variation/overlap-style objectives for sampling. Explore RL/GRPO with simulated accepted-length rewards only after supervised baselines are stable.

Do not equate draft top-1 accuracy with throughput. Optimize committed target tokens/sec under exactness and memory constraints.

## 8. Correctness contract

- Greedy output matches target-only reference exactly.
- Sampling preserves target distribution through exact rejection sampling.
- Target verifier remains final authority.
- Rejected suffix cache rolls back correctly; loop state remains aligned to target T.
- Tool calls, JSON/grammar output, stop sequences, reasoning markers and end-of-turn tokens are tested.
- Target/drafter manifests match model, tokenizer, template, adapter order, loop config and quantization.

## 9. Training sequence

1. Reproduce target-only baseline.
2. Apply/train harness adapter while freezing base.
3. Collect traces from the adapted target.
4. Train aligned draft baseline.
5. Sweep lengths 1..12.
6. If looping is enabled, collect at fixed T and retrain/validate drafter.
7. Compare generic vs adapter-aligned vs loop+adapter-aligned drafts.
8. Add EAL / sampling-overlap loss.
9. Integrate MTP, EAGLE-3, DFlash2, DSpark, XPress, Medusa and n-gram independently.
10. Only then try candidate fusion/tree verification.

Use held-out tasks and paired prompts. Keep a no-draft target baseline for every adapter/loop profile.

## 10. References

- [Apple adapter workflow](https://developer.apple.com/apple-intelligence/foundation-models-adapter)
- [vLLM Speculators algorithm guide](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/)
- [DFlash repository](https://github.com/z-lab/dflash)
- [EAGLE-3](https://arxiv.org/abs/2503.01840)
- [DFlash](https://arxiv.org/abs/2602.06036)
- [DSpark](https://arxiv.org/abs/2607.05147)
- [Acceptance-aware speculative training](https://arxiv.org/abs/2609.24150)
- [Speculative decoding survey (2025)](https://arxiv.org/abs/2502.19732)
- [Speculative decoding survey (2024)](https://arxiv.org/abs/2401.07851)
- [Inkling-2-Mini DFlash2 reference](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) — separate architecture, method reference only.
