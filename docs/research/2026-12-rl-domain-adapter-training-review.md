# Reinforcement learning and domain-adapter training research

**Snapshot:** 2026-12-05  
**Status:** Research review; external recipes/results require independent reproduction.

## Executive direction

Use the least expensive training method that fixes an observed failure:

1. Reuse a compatible public adapter or training recipe.
2. SFT/QLoRA when good demonstrations exist and the desired behavior is clear.
3. DPO or another preference method when reliable chosen/rejected pairs exist but no executable verifier.
4. GRPO-family RL when tasks have robust programmatic outcomes.
5. APEX-style off-policy/on-policy filtering or MoE-specific methods only after a stable baseline.

Initial RL domains should have objective outcomes: code compile/test success, exact tool-call validity, structured output, and defensive security analysis with validated evaluation. Avoid vague “make it smarter” reward objectives.

## 1. Method selection

| Method | Core mechanism | Suitable use | Main caveat |
|---|---|---|---|
| SFT | Learn from demonstrations | Domain behavior, output contract, tool protocol | Can imitate examples without robust generalization |
| QLoRA | LoRA training on a quantized frozen base | Parameter-efficient adaptation under memory limits | Training representation and effective-base compatibility matter |
| DPO | Optimize chosen vs rejected completions | Curated preference pairs | Noisy preferences can train undesirable behavior |
| PPO | Policy gradient with critic/value estimation | Dense reward and mature RL stack | Critic memory/compute and tuning overhead |
| GRPO | Group sampled rollouts and normalize outcome rewards without a separate critic | Math, code tests, schema/tool correctness | All-equal groups, length effects and reward design |
| Dr.GRPO | Changes GRPO normalization to address length/difficulty bias | Long reasoning where normalization bias is measured | Must compare against vanilla GRPO on same tasks |
| DAPO | GRPO-family clipping, dynamic sampling, token-level loss and overlong-reward handling | Long-response RL with uneven rollout outcomes | More moving parts; recipe-specific |
| GSPO | Sequence-level importance weighting/clipping | Long outputs and MoE training stability | Newer method; validate on exact architecture |
| REINFORCE++ | Batch/global advantage normalization without critic | Simpler outcome-reward training | Less prompt-local difficulty normalization |
| APEX RL | Tests how well offline examples align with current on-policy generations, then gates GRPO and weights SFT | Reusing external expert data | Additional statistical filter and threshold calibration |

## 2. APEX: off-policy guidance and on-policy exploration

Source: [APEX, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.329/).

This APEX is distinct from the quantizer and speculation controller. It compares sequence-level perplexity distributions of current on-policy generations and candidate offline data, then adapts use of SFT and GRPO. Its goals include filtering incorrect or distribution-shifted offline samples and retaining examples that are compatible with the current policy.

This is relevant to public HF models/datasets, teacher-generated traces and VIVERE output: downloaded data should not be mixed indiscriminately into online RL. First test whether it is correct and distribution-compatible with the base model and task.

The authors report gains against SFT-then-RL on their math and general-reasoning benchmarks. Treat those as paper claims, not expected Qwen4 gains.

## 3. Official Qwen4 domain-reward recipe

The [Hugging Face Qwen4 guide](https://huggingface.co/blog/qwen4) demonstrates cyber-defense fine-tuning with TRL asynchronous GRPO. The workflow scores structured incident triage/evidence outputs and evaluates intermediate adapter checkpoints.

The useful transfer is the recipe and verifier-driven reward design, not the exact benchmark score. The guide's small pilot also demonstrates why checkpoint selection must use held-out results: a later training checkpoint was not necessarily the best one.

Candidate verifiers for llm.asm:
- compile/build/test success for code;
- exact function name and arguments for tool calls;
- JSON/schema validity;
- citations that resolve to supplied source spans;
- defensive-security findings checked against validated task outcomes and false-positive costs.

Keep each reward component explicit and bounded. Do not reward plausibility where correctness can be measured.

## 4. Staged recipe

### A — freeze data and baseline
Pin base, tokenizer/template, data sources/licenses/hashes, train/validation/test splits and model/task revision. Deduplicate against evaluation data. Record task failure categories before training.

### B — SFT/QLoRA
Reuse a compatible public adapter first. Otherwise train one specialist on high-quality examples. Compare target modules/rank and dataset quality before increasing rank. Retain checkpoints; select by held-out task outcomes and successful-task cost, not training loss alone.

### C — verifiable RL
Add GRPO only where rewards are reliable. Log reward terms independently. Test all-zero/all-equal groups, reward hacking, length inflation, retries and invalid tool trajectories. Compare DAPO, Dr.GRPO or GSPO only when the associated failure mode is present. Measure rollout throughput separately from optimizer throughput.

### D — offline/on-policy mixing
Compare pure SFT, SFT→GRPO, filtered offline+GRPO and an APEX-style gate. Sweep offline-data ratio, data quality and filter thresholds on validation only. Keep on-policy generations as a distribution reference.

## 5. Adapter and runtime implications

Training output may be one joint multi-domain LoRA, a small specialist portfolio, or a correction adapter. Training method does not decide runtime routing. Compare one joint adapter and specialists at matched training/data budgets.

An adapter is not automatically compatible with a different quantized base, pruned expert count, loop sidecar or tokenizer. Effective-target identity must include those transformations.

## 6. Hardware feasibility

The local GPUs are useful for inference and smaller adapter experiments, but full Qwen4-scale RL rollouts may require a substantially different resource envelope. Before selecting Qwen4-35B-A3B, measure memory for frozen base, adapter/optimizer state, activations, rollout KV, group size, sequence length, reference log-prob computation and verifier throughput.

A recipe demonstrated on A100/H100/H200 must not be assumed practical on the 2×16 GB V100 server or 16 GB RTX 5060 Ti. Validate the pipeline on a smaller compatible model first.

## 7. Acceptance

Record base/adapter/data/config hashes, licenses, split provenance, verifier accuracy, reward components, pass@1/pass@k or exact task correctness, general/OOD regression, successful-task latency including retries, training tokens/rollouts/GPU-hours, memory and checkpoint-selection rationale.

The target is a capability gain per training and inference cost, not simply higher reward or lower training loss.

## 8. References

- [APEX: Off-Policy Guidance and On-Policy Exploration](https://aclanthology.org/2026.findings-emnlp.329/)
- [Qwen4 official training guide](https://huggingface.co/blog/qwen4)
- [TRL](https://huggingface.co/docs/trl/index)
- [DAPO](https://github.com/BytedTsinghua-SIA/DAPO)
- [GSPO](https://arxiv.org/abs/2507.18071)
- [OpenRLHF](https://openrlhf.readthedocs.io/en/latest/algorithms.html)
- [PEFT](https://huggingface.co/docs/peft/index)
