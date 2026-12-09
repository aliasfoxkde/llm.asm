# AI work record — P0.19b constrained-choice protocol v7

- **Date:** 2026-12-08 UTC.
- **Task:** P0.19b.2 — correct the v6 question 8533 output-cap failure.
- **Repository / branch:** `/nas/Temp/repos/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Starting commit:** `8322804`.
- **Skills:** repository `task-execution`, `benchmarking`, `hardware-inventory`, and `docs-maintenance` procedures applied.
- **Tools:** Python 3, unittest, Ruff, Git, SSH to `mkinney@192.168.0.203`, pinned upstream llama.cpp source at `72a780e6a6b5e64aee96379f67765760003d7948`.
- **Finding:** v6 all-arm warm-up passed, but the Qwen4 adapter generated 4096 final-content tokens (8742 characters) for question 8533 in 2426.149 seconds, ignoring the request for one letter. The response contained no reasoning channel. No score was produced.
- **Source verification:** the pinned upstream `tools/server/server-common.cpp` reads a `grammar` field from chat completion requests; `tools/server/server-schema.cpp` declares it as GBNF-constrained generation; pinned unit tests cover chat-completion grammar. This is source-verified, while runtime behavior remains pending.
- **Change:** v7 sends a per-item grammar restricting output to the available option-letter range, verifies the parsed answer is within that item's choices, records a pass/fail cap status, and exits nonzero when the cap gate fails. Warm-ups are now constrained multiple-choice calls. The research protocol states the resulting constrained-choice limitation; every arm uses the same rule.
- **Tests:** `python3 scripts/test_mmlu_pro_cpu_pilot.py` (18 passed), Ruff check and format, `py_compile`, and `git diff --check` passed. Remote all-arm preflight and adapter cap probe are not yet run.
- **Evidence:** [v6 cap failure and raw evidence](2026-12-08-p0-19b-zero-effort-cap-probe-v6.md); [v7 protocol manifest](evidence/2026-12-08-p0-19b-cpu-protocol-v7.json); [protocol research](../research/2026-12-07-mmlu-pro-cpu-comparison-protocol.md).
- **Limitations:** no quality score; no `llm.asm` inference claim; P0.7/P0.10 still block expanded GPU comparisons.
