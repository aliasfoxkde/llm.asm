# Current project state

Updated 2026-12-08. This page is a compact handoff; phase checklists own task status, reports own results, and the [archived chronology](../history/2026-12-08-memory-chronology-archive.md) preserves prior memory entries.

## Branch and recent work

- Repository: `aliasfoxkde/llm.asm`; active branch: `planning/inkling-cpu-quant-hybrid-autotune`.
- Latest pushed commit at handoff: `3fe1144` (GPU route audit, v7 gates, and evidence); P2.7 smoke and P2.8 source audit are now documented for the next commit. `b7b1b7a` adds the early GPU capability guard; `4c0646e` compacted current-state docs. `8571d89` pins P0.19b v7.
- P0.19b v6 correctly exposed a pathological adapter answer: question 8533 exhausted 4096 completion tokens after 2426.149 s, with 8742 final-content characters and no valid choice. No answer was scored.
- Protocol v7 now sends item-specific GBNF grammar restricting output to that question’s available choice letters; scorer validates availability and cap probe fails closed unless it returns a valid letter with `finish_reason=stop`. This is constrained multiple-choice evaluation, not free-form instruction-following.
- The v7 all-arm T5500 preflight passed at `192.168.0.203` on CPUs 0–5. Each arm returned one available choice under grammar and stopped normally (32.334 s Qwen4 base, 32.512 s Qwen4+Pi-Agent v2, 51.976 s Inkling). See `docs/history/2026-12-08-p0-19b-constrained-output-preflight-v7.md` and its evidence folder. Adapter cap probe passed: valid available choice, `stop`, 2 completion tokens in 94.153 s; it was incorrect and is not a score. Full three-arm CPU pilot is now running under PID 442520 on CPUs 0–5, with telemetry PID 442521. The runner has entered Qwen4+Pi-Agent v2 arm 1/3; its first response is in progress and no scored rows are saved yet at the latest check. Persistent output is `/home/mkinney/benchmarks/p0-19b-cpu-pilot-v7-20261208/output`; runner and telemetry logs are siblings.

## Hardware and safety

- T5500 is accessed by numeric IP only: `192.168.0.203`.
- GPU0 belongs to the user’s hosted service; do not stop or reconfigure it. It showed 14,855 MiB allocated and 0% utilization at the latest v7 check.
- GPU1 is the V100 16 GiB target; it showed 0 MiB/0% at the latest check. Previous bounded upstream smoke does not qualify expanded load.
- The user authorizes bounded single-GPU1 testing under the configured 150 W limit. The historical 188 W sample and unidentified physical PSU/carrier/cabling still block sustained stress and dual-GPU qualification. Do not raise the limit or touch GPU0. The project PTX path rejects V100 CC7.0 before module load.
- P0.10 continues to gate RTX runtime use.

## Proven implementation and limits

- P1 has extensive deterministic scalar C and x86-64 assembly arithmetic validation for Inkling model-backed slices, including IQ3_XXS×Q8_K expert routes and connected FFN/convolution traces. These are bounded graph slices, not a full Inkling runtime.
- P1.438’s project-owned SSSE3 IQ2_XXS×Q8_K gate/up path passed interleaved parity/performance runs on both hosts; see its report and task evidence.
- No full Qwen4 inference path exists in `llm.asm`; upstream llama.cpp runs and model results are references only.
- Python tools are orchestration, artifact validation, benchmark, and analysis utilities. Production inference kernels/runtime are native C/assembly/PTX.

## Active gates

1. Archive and validate all three arms from the active 100-item CPU pilot; resume from committed evidence if T5500 reboots; report quality and performance per the pinned protocol and retain all raw evidence.
2. Continue the P1.439 CPU row candidate through its cross-host acceptance gate without overlapping the CPU pilot.
3. Collect P0.7 physical/power evidence before sustained or dual-GPU V100 testing; keep GPU0 untouched.

P2.8 source audit identifies the current module floor, host symbol-table constraint, DP4A fallback candidate, and CC7.5/8.0 entries to exclude. The first implementation test must use a model-backed Qwen3 path; Qwen4 remains unsupported by this runtime.

## Documentation authority

The production GPU host checks selected-device capability and rejects V100 CC7.0 before module load. A separate test-only CC7.0 PTX vector-add was JIT-loaded and passed all 16 values on physical GPU1; GPU1 returned to idle at 0 MiB/0% under the configured 150 W limit. This is not model inference. See `docs/history/2026-12-08-gpu-route-audit.md`, `docs/history/2026-12-08-p2-7-volta-smoke.md`, and `docs/research/2026-12-08-volta-subset-implementation-audit.md`.

Use [task index](../TASKS.md), [phase checklists](../tasks/README.md), [feature matrix](../FEATURES.md), [roadmap](../ROADMAP.md), and [benchmark protocol](../benchmarks/README.md) for current status and requirements. The chronology archive is historical only.
