# Task index

**Authority:** phase checklists in [tasks/](tasks/README.md) own atomic task status and acceptance evidence. This page is navigation; [ROADMAP.md](ROADMAP.md) is strategic overview.

## Current execution order

| Phase | Focus | Task list | Entry condition |
|---|---|---|---|
| DOC | Documentation and AI-agent governance validation | [DOC track](tasks/documentation-ai-governance.md) | Validate authored structure in actual clients/hosts |
| P0 | Source, hardware, model and baseline inventory | [Phase 0](tasks/phase-0-source-hardware-model-baseline.md) | Start here |
| P1 | CPU portability, runtime dispatch and quantization | [Phase 1](tasks/phase-1-cpu-dispatch-quantization.md) | P1.1–P1.60 CPU dispatch/Q4 and bounded Inkling metadata/reference work are complete or explicitly deferred. P1.61 is blocked by T5500 network reachability before target inventory; P1.62–P1.121 establish actual and generic-reader parity across both pinned Inkling artifacts; P1.122–P1.154 cover metadata, model/adapter fixtures, all-tensor reader parity and scalar operator oracles. P1.155–P1.162 add increasingly connected synthetic scalar operator traces. P1.158 audits NVIDIA/Intel/Tinygrad strategies; P1.159–P1.160 improve CPU dispatch reporting in benchmark manifests. P1.161 reruns local CPU dispatch/Q4/SAFE_CPU regression and maps cross-phase blockers. P1.163 reconciles scalar-oracle coverage with graph gates. P1.164 validates one bounded real Q5_K row; P1.165 validates it with a model-derived activation and upstream logit; P1.166 validates all 200,058 unpadded logits using bounded Q5_K row streaming and Q8_K activation quantization. P1.167 maps the runtime seam and confirms the current Qwen3 container/loader/matmul path cannot execute Inkling2Loop. The existing P1.140 contract design remains the architecture boundary. P1.168 adds a baseline-safe scalar Q5_K×Q8_K assembly row operator; synthetic and actual-row parity plus Qwen3 SAFE_CPU regressions pass. P1.169 adds a streamed multirow assembly Q5_K×Q8_K matvec; all 200,058 logits match the C oracle exactly and pinned upstream within `4.01e-5`. P1.170 implements a baseline-safe assembly Q8_K quantizer; synthetic and captured P1.165 activation blocks match independent C and Python references exactly, with no AVX instructions. P1.171 feeds assembly-quantized captured activations into the streamed full output matvec; all 200,058 rows match C exactly and pinned upstream within `4.01e-5`. P1.172 adds a typed C Q5_K row-range API; synthetic and full output-head validation pass through bounded views. P1.173 captures `blk.0.attn_gate.weight` input/output from a pinned upstream evaluation callback; all 3,072 outputs match the C oracle and upstream within `1.43e-5`. P1.174 captures and validates all Q5_K projection uses for the fixed prompt, including repeated loop visits. P1.175 maps all 1,073 graph matrix operations to source/runtime formats. P1.176 adds a baseline-safe Q6_K×Q8_K scalar row operator. P1.177 validates all 119 fixed-prompt Q6_K graph uses across 49 tensors through the typed range API; assembly/C is exact and upstream max error is `1.32e-5`. P1.178 validates all 30 fixed-prompt Q4_K uses across 22 tensors; assembly/C is exact and upstream max error is `1.39e-5`. P1.179 audits IQ4_NL expert-indexed `MUL_MAT_ID` uses and proves the pinned CPU activation type is Q8_0. P1.180 validates all 360 captured IQ4_NL/Q8_0 expert routes (assembly/C exact; upstream max error `7.15e-7`). P1.181 defines and tests stable indexed route grouping and output scatter against pinned upstream. P1.182 validates exact indexed route grouping/scatter across token positions 0 and 7 for 45 nodes and 720 routes. P1.183 composes grouping, Q8_0 packing, IQ4_NL expert row projection and scatter with exact synthetic C-oracle parity. P1.184 validates 720 model-backed routes at token positions 0 and 7 with exact assembly/C parity and upstream max error `1.91e-6`; P1.185 validates all 2,880 routes across all eight prompt positions with exact assembly/C parity and upstream max error `8.16e-4`. P1.186–P1.191 now extend the fail-closed loading boundary through loop metadata, graph visits, state layout/ownership and a scalar convolution transition; P1.192 validates one model-backed static convolution against a pinned upstream capture; P1.193 validates a model-backed dynamic full-attention K convolution; P1.194 validates the paired dynamic V convolution and verifies K/V state-slice isolation; P1.195 derives and validates all per-layer recurrent convolution slices; P1.196 validates the layer-5 attention-output and FFN-output slices at planner offsets 2048 and 4352 with model-backed captures and full out-of-slice sentinel checks. P1.197 binds all four roles to checked C convolution descriptors and reruns five model captures through the new API. P1.198 combines each slice with the validated 48-visit topology and owns state-slot selection. P1.199 proves bitwise bulk/two-chunk/reset-replay parity and nonselected-slot isolation across five model-backed captures. P1.200 validates `blk.6.attn_post_conv.weight` for all core passes at slots 6, 24 and 36. P1.201 validates dynamic K/V at layer 11 across all core passes and their distinct slots; P1.202 is next to exercise all four convolution roles together in shared state. Inkling graph inference remains unsupported; P0 GPU gates remain closed.
| P2 | GPU architecture compatibility and multi-GPU | [Phase 2](tasks/phase-2-gpu-architecture-multigpu.md) | P0 accepted; T5500 safety gate before load tests |
| P3 | Shared host tables, expert residency and hybrid execution | [Phase 3](tasks/phase-3-shared-memory-expert-residency.md) | CPU/GPU paths independently validated |
| P4 | Discovery, autotuning and profile persistence | [Phase 4](tasks/phase-4-autotuning-profiles.md) | Stable backend measurements |
| P5 | Configuration modes, CLI and dashboard | [Phase 5](tasks/phase-5-configuration-ux.md) | Runtime controls stable |
| P6 | ARM64, Android and low-power edge inference (future/stretch) | [Phase 6](tasks/phase-6-arm64-android-mobile.md) | P0–P5 stable; explicit go/no-go |

DOC can proceed alongside P0. P6 is downstream, not a prerequisite for the current x86/NVIDIA workstream. Feasibility research may be refined earlier, but implementation must not displace P0–P5 without explicit reprioritization.

## Authoritative references

- [Project overview and docs map](README.md)
- [Feature and support matrix](FEATURES.md)
- [Full implementation plan](planning/2026-12-03-inkling-cpu-gpu-quant-autotune.md)
- [Hardware and heterogeneous-memory architecture](research/2026-12-03-heterogeneous-memory-residency.md)
- [ARM64 and Android feasibility](research/2026-12-04-arm64-android-mobile.md)
- [CPU quantization and hybrid research](research/2026-12-03-cpu-quant-hybrid.md)
- [Benchmark protocol](benchmarks/README.md)
- [Agent instructions](instructions/AGENT.md)
- [AI workflow](instructions/AI-WORKFLOW.md)
- [Handoff template](instructions/handoff-template.md)
- [Skills](skills/README.md) · [Tools](tools/README.md)
- [Decision log](planning/decision-log.md)
- [Current project memory](memory/current-state.md)
- [History](history/README.md)
- [Validated knowledge](knowledge/README.md)

## Status model

Use exactly one status per task: todo, doing, blocked, done, or dropped. Done requires acceptance evidence; blocked requires a concrete blocker and unblock condition; unstarted work remains todo. Dropped tasks retain rationale. Keep phase checklist, index, roadmap and history consistent.

## Task completion record

Record task ID, date, commit/PR, scope, commands/tests, hardware/software, results, raw artifacts, quality result and limitations. A code commit alone is not evidence of correctness.

## Current priority

P0.18 accepted the inventory with remaining hardware/runtime gaps explicitly blocked. P0.8 topology capture and P0.13 metadata checks for both the prior IQ3_XS candidate and official IQ3_S fixture are complete. P0.7 V100 physical integration and P0.10 idle/locked RTX runtime remain blocked; P0.11 complete `llm.asm` Inkling/GPU regression cannot pass until an Inkling runtime exists. The latest known locked sample found the RTX 99% utilized and each V100 with about 14.8 GiB allocated by an existing `llama-server`. P0.11a added the pinned upstream llama.cpp Inkling IQ3_S CPU reference baseline; P0.15a confirmed 192 Pi-LoRA tensors load upstream; P0.11b documented the runtime gap; P0.11c preserved deterministic base/adapter logits. P1.17–P1.24 cover CPU-only loop/controller references, 156 controller tensor mappings, topology mismatch, schema proposal and all 704 metadata records. P1.26–P1.34 validate Q8_0 decoding/repacking against a compiled C transcription, including all 11 actual source tensors and one assembly-matmul row. P1.35 records the original 15 source type IDs. Subsequent tasks verified reader decoding for all actual IQ4_NL/Q4_K/Q5_K/Q6_K tensors and added a standalone IQ3_S decoder; P1.62 is not converter/runtime support. Six remaining quant types (30 tensors) still lack decoders; three Q2_0 tensors remain blocked by the Qwen3-only converter guard. `llm.asm` still does not load/run Inkling; GPU/hybrid work remains closed. P0.11 Qwen3 CPU baselines on Fedora AVX2 and T5500 SAFE_CPU remain the supported measured baselines. P1.13/P1.14 quality and CPU benchmark evidence is Qwen3-specific. P2.1 found V100 CC7.0 below the PTX CC8.0 floor; P2.2 captured inventory only. No new GPU load, profiling, Volta, or hybrid test was run.
