# Recurrent-depth adaptation of Qwen4-35B-A3B

**Snapshot:** 2026-12-05  
**Status:** Research proposal. No looped-Qwen4 runtime support is claimed by llm.asm.

## Thesis and correct interpretation

This is not an agent loop, repeated prompt, or hidden text generation. Adapt the transformer so a trained middle block is executed recurrently, with learned cross-pass state/mixing. The same request representation passes through that core T times, performing extra latent computation without emitting intermediate reasoning tokens.

The hypothesis is that a small number of recurrent passes can replace some externally autoregressive reasoning tokens at lower wall time and context cost. It is not proven to be equivalent to CoT. A loop pass executes real transformer layers and needs compute, memory bandwidth and recurrent-state/cache allocations.

Keep three controls separate:
1. External reasoning tokens / native thinking mode.
2. Internal recurrence depth T.
3. Speculative decoding using a separate drafter and exact target verification.

## Concrete Qwen4 starting points

A public Qwen4-35B-A3B looped adaptation now exists: [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). Its model card describes:
- Qwen4's 40-layer hybrid network, with a one-time prelude L0–L11, repeated core L12–L27 (16 layers) and one-time coda L28–L39.
- Four cross-pass mixers / hidden-channel workspace components at selected core locations.
- A reported 22.8 MB loop sidecar and a configuration with zero active layer-LoRA weights at inference.
- Trained T=2 and T=3 profiles.
- Author-reported results on an 8-suite, 681-problem scorecard. These are publisher/developer claims, not independent llm.asm results.

For that specific 12 + 16 + 12 topology, logical layer visits are:

| T | Layer visits | Relative to T=1 |
|---:|---:|---:|
| 1 | 40 | 1.00x |
| 2 | 56 | 1.40x |
| 3 | 72 | 1.80x |
| 4 | 88 | 2.20x |
| 5 | 104 | 2.60x |

These are layer-visit counts, not FLOPs or latency. MoE dispatch, Gated DeltaNet state, QSA KV state, kernel efficiency and memory traffic alter actual cost. Other adapters can use different loop windows.

Additional references:
- [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen): Qwen4 wrapper and pass-specific cache/state logic.
- [SargeDev 2X adapter](https://huggingface.co/SargeDev/Qwen4-35B-A3B-Looped-2X-adapter): different loop window/adapter composition.
- [xupremix Looped Qwen4](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B): alternate T=1..4 recipe; evaluate its small public benchmark cautiously.
- [jayasuryajsk Stage2](https://huggingface.co/jayasuryajsk/Looped-Qwen4-35B-A3B-Stage2): staged verbal-CoT-to-silent-loop and RLVR/GRPO research.

Do not assume these sidecars or wrappers are interchangeable. Pin model revision, config, code commit, license and artifact hashes before reuse.

## User-facing profile hypothesis

| Profile | Candidate mapping | Status |
|---|---:|---|
| No reasoning | Native target, T=0 / loop adapter off | Baseline |
| Low | T=1 | Must compare with adapter-disabled baseline |
| Medium | T=2 | Public exemplar exists |
| High | T=3 | Public exemplar exists |
| XHigh | T=4 | Requires trained/evaluated T=4 profile |
| Research | T=5+ | Not enabled until trained and validated |

This is a candidate mapping only. Preserve separate thinking_mode and loop_count settings. Also test hybrid internal recurrence + external reasoning. Do not equate a client's high label to T=3 before benchmarking.

## Effective target and adapter order

Recommended lineage:

Qwen4 base (frozen) → harness/task LoRA (Pi/OMP/tool specialization) → loop adaptation trained against that effective target → selected T → optional drafter trained against this final effective target.

Keep the base immutable and store ordered adapter hashes. LoRAs do not necessarily commute. Test base only, harness LoRA only, loop adapter only, harness-then-loop, and joint/merged recipes if supported. The first candidate should match deployment reality: specialize for the harness, then adapt recurrence to the specialized target.

Apple's [adapter workflow](https://developer.apple.com/apple-intelligence/foundation-models-adapter) gives a useful precedent for training a matching draft from the post-adapter target checkpoint; Apple tooling is a process reference, not a runtime dependency.

## Runtime contracts

The architecture adapter must describe:
- prelude/core/coda layer map and exact pass count;
- workspace, mixers, gates and pass-conditioned components;
- Gated DeltaNet recurrent state semantics per pass;
- QSA KV state and pass-specific cache ownership;
- MoE router/expert behavior across passes;
- exact PLE/Engram execution placement;
- positions, RoPE, masks, sampling and exit behavior.

Public wrappers allocate pass-indexed cache slots. Do not reuse state between passes or append passes to user token positions unless the trained design explicitly specifies it. First reproduce the reference wrapper's logits/hidden-state traces for each T; only then plan NASM/PTX implementation.

## Does recurrence replace external reasoning?

It may reduce external reasoning tokens because it adds computation over hidden states without sampling, serializing and storing a new token each pass. It may also reduce context/KV growth from visible reasoning traces.

It may lose because the repeated core is real compute, recurrent cache can grow with T, and fixed recurrence may not replace flexible multi-step planning, tool use, search or explicit verification. NLL improvements do not establish task success. The user's proposed ~50% visible reasoning-token saving per tier is a hypothesis to test, not an expected result.

## Experimental matrix

Compare native Qwen4 with reasoning off and standard low/medium/high/XHigh modes; looped T=1/2/3 then T=4/5; looped + external reasoning; training-free loop conversion; harness LoRA only; and harness + loop adapter.

Workloads: GSM8K, MATH-500, AIME24/25, GPQA, MMLU-Pro, HumanEval, MBPP, suitable SWE/Terminal-Bench tasks, BFCL/Pi tool trajectories, long-context retrieval and simple direct tasks.

Record task accuracy/pass@k, TTFT, end-to-end wall time, inter-token p50/p95, loop compute per pass, visible tokens, internal reasoning tokens, cache/state/PLE footprint, peak VRAM/RAM, energy/task and useful tasks/sec. The primary comparison is quality-matched wall time. Use paired prompts, confidence intervals, benchmark/grader hashes and sealed holdouts.

## Complexity router experiment

First build fixed-depth curves. Then compare fixed T, deterministic heuristic routing, OpenCodifier/task-class prior plus calibrated complexity prediction, and an oracle best-T upper bound. Select the minimum T that meets a declared quality floor. Measure unnecessary-loop rate, under-compute/false-simple rate, router overhead and quality regressions. Start with one decision per request; variable T per chunk is later research because state/cache migration is nontrivial.

## Training and gates

1. Reproduce an available looped checkpoint with its reference runtime.
2. Reproduce native Qwen4 baselines on the same data.
3. Apply/train the intended harness adapter.
4. Train or verify the loop adapter against that effective target.
5. Start T=2/3; train and evaluate T=4/5 instead of blindly repeating more passes.
6. Explore latent-CoT distillation and RLVR/GRPO only after supervised baselines.
7. Preserve checkpoints, hashes, configs, seeds, data provenance and negative results.

Do not assume Qwen4 LoRA/loop training fits RTX 5060 Ti 16 GB or dual V100 16 GB. Estimate activations, optimizer state, checkpoint/PLE memory, context and offload before scheduling; a larger GPU system may be required.

Promote only when compatibility, reference parity, state/cache semantics, task quality, latency, tool correctness and memory gates pass. Lower visible tokens with longer latency is not a win.

## References

- [Looped Qwen4 checkpoint](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
- [8-suite scorecard](https://github.com/jasontitus/loopedqwen/blob/main/docs/SCORECARD_QWEN4_35B.md)
- [loopedqwen source](https://github.com/jasontitus/loopedqwen)
- [Reasoning with Latent Thoughts](https://arxiv.org/abs/2502.17416)
- [Closing the Loop: Practical Training Recipes](https://arxiv.org/abs/2610.00673)
- [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872)
- [Skip a Layer or Loop it?](https://arxiv.org/abs/2507.07996)
