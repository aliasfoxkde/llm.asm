# Task index

**Authority:** phase checklists in [tasks/](tasks/README.md) own atomic task status and acceptance evidence. This page is navigation; [ROADMAP.md](ROADMAP.md) is strategic overview.

## Current execution order

| Phase | Focus | Task list | Entry condition |
|---|---|---|---|
| DOC | Documentation and AI-agent governance validation | [DOC track](tasks/documentation-ai-governance.md) | Validate authored structure in actual clients/hosts |
| P0 | Source, hardware, model and baseline inventory | [Phase 0](tasks/phase-0-source-hardware-model-baseline.md) | Start here |
| P1 | CPU portability, runtime dispatch and quantization | [Phase 1](tasks/phase-1-cpu-dispatch-quantization.md) | P1.1–P1.60 CPU dispatch/Q4 and bounded Inkling metadata/reference work are complete or explicitly deferred. P1.61 is blocked by T5500 network reachability before target inventory; P1.62–P1.121 establish actual and generic-reader parity across both pinned Inkling artifacts; P1.122 maps all tensor records to source roles; P1.123 validates both GGUF metadata headers; P1.124 matches pinned tokenizer IDs and parses the template; P1.125 rejects a label-only Inkling template selector; P1.126 records a fresh current-head Fedora Qwen3 CPU baseline and 16/16 server response tests; P1.127 records a four-chunk CPU Qwen3 PPL screen; P1.128 binds the runtime proposal to pinned tokenizer/template evidence while remaining non-executable; P1.129 renders one pinned chat turn and identifies that the template ignores `add_generation_prompt`; P1.130 resolves exact EOS/EOT identities and pinned upstream stop fallback for both artifacts; P1.131 adds an offline 704-record preflight that always keeps conversion disabled; P1.132 defines and emits a versioned, metadata-only Inkling sidecar; P1.133 independently validates its serialized 704-record metadata; P1.134 reconciles pinned adapter config and tensor structure; P1.135 verifies vLLM target names against its inventory; P1.136 finds stable base weight content across five pre-publication revisions; P1.137 confirms the released training recipe does not pin the exact base revision; P1.138 verifies all 192 PEFT/vLLM adapter tensor payloads match byte-for-byte; P1.139 sets complete one-prompt CPU top-logit parity as the first executable Inkling gate; P1.140 defines an isolated Inkling CPU boundary with staged correctness gates; P1.141 joins model/input/sidecar/adapter evidence in a non-executable contract; P1.142 validates saved upstream base/adapter logit fixtures and hashes; P1.143 adds a future-output comparator without inference; P1.144 adds a read-only 704-tensor view catalog; P1.145 verifies the pinned 11.4 GB IQ3_S source file and bounded raw tensor reads; P1.146 proves actual Q5_K parity for `output.weight`; P1.147 matches all 704 local GGUF header records and rechecks prior per-type decoder coverage; P1.148 matches all 704 local generic-reader decoded hashes to their existing oracle records; P1.149 confirms source equations are available but no upstream intermediate tensors are recorded; P1.150 adds deterministic scalar controller and residual-mixing fixtures validated against an independent C transcription; P1.151 adds synthetic static/dynamic convolution and recurrent-history tail fixtures checked against compiled C; P1.152 adds relative-bias and sink-aware attention score/softmax fixtures validated against compiled C; P1.153 adds sigmoid top-k routing and normalized expert-output aggregation; P1.154 adds bounded and passthrough SITU activation fixtures. Next: P1.155, one synthetic source-ordered physical-layer trace. Inkling inference remains unsupported and P0 GPU gates remain blocked.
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
