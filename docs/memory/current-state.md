# Current project state

Updated 2026-12-08. This page is a compact handoff; phase checklists own task status, reports own results, and the [archived chronology](../history/2026-12-08-memory-chronology-archive.md) preserves prior memory entries.

## Branch and recent work

- Repository: `aliasfoxkde/llm.asm`; active branch: `planning/inkling-cpu-quant-hybrid-autotune`.
- Latest pushed commit at handoff: `8571d89` (P0.19b v7 constrained-choice runner and protocol).
- P0.19b v6 correctly exposed a pathological adapter answer: question 8533 exhausted 4096 completion tokens after 2426.149 s, with 8742 final-content characters and no valid choice. No answer was scored.
- Protocol v7 now sends item-specific GBNF grammar restricting output to that question’s available choice letters; scorer validates availability and cap probe fails closed unless it returns a valid letter with `finish_reason=stop`. This is constrained multiple-choice evaluation, not free-form instruction-following.
- T5500 v7 all-arm preflight is currently running at `192.168.0.203` under PID 436181, CPU-only on CPUs 0–5. It is still in model-artifact verification at the latest check; no model has been loaded by this run. Output: `/tmp/p0-19b-constrained-output-preflight-v7-20261208`; logs are sibling files under `/tmp`.

## Hardware and safety

- T5500 is accessed by numeric IP only: `192.168.0.203`.
- GPU0 belongs to the user’s hosted service; do not stop or reconfigure it. It showed 14,855 MiB allocated and 0% utilization at the latest v7 check.
- GPU1 is the V100 16 GiB target; it showed 0 MiB/0% at the latest check. Previous bounded upstream smoke does not qualify expanded load.
- P0.7 blocks expanded V100 load: historical power telemetry reached 188 W against a configured 150 W limit, and physical PSU/carrier/cabling/slot routing evidence has not reconciled it. Do not run GPU stress, project Volta kernels, or hybrid scheduling until the checklist gate passes.
- P0.10 continues to gate RTX runtime use.

## Proven implementation and limits

- P1 has extensive deterministic scalar C and x86-64 assembly arithmetic validation for Inkling model-backed slices, including IQ3_XXS×Q8_K expert routes and connected FFN/convolution traces. These are bounded graph slices, not a full Inkling runtime.
- P1.438’s project-owned SSSE3 IQ2_XXS×Q8_K gate/up path passed interleaved parity/performance runs on both hosts; see its report and task evidence.
- No full Qwen4 inference path exists in `llm.asm`; upstream llama.cpp runs and model results are references only.
- Python tools are orchestration, artifact validation, benchmark, and analysis utilities. Production inference kernels/runtime are native C/assembly/PTX.

## Active gates

1. Complete P0.19b v7 all-arm warm-up preflight.
2. Run the constrained adapter question 8533 cap probe; only proceed if it stops with a valid available choice.
3. Run/resume the 100-item CPU pilot only after both runtime gates pass; report quality and performance per the pinned protocol and retain all raw evidence.
4. Continue the P1.439 CPU row candidate through its cross-host acceptance gate without overlapping the CPU pilot.
5. Resolve P0.7 physical/power evidence before expanded V100 testing; keep GPU0 untouched.

## Documentation authority

Use [task index](../TASKS.md), [phase checklists](../tasks/README.md), [feature matrix](../FEATURES.md), [roadmap](../ROADMAP.md), and [benchmark protocol](../benchmarks/README.md) for current status and requirements. The chronology archive is historical only.
