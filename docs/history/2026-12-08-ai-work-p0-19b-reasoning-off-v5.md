# AI work record — P0.19b direct-answer protocol v5

- **Date:** 2026-12-08.
- **Task:** P0.19b.2 — diagnose the failed 4096-token probe and revise the CPU quality pilot protocol.
- **Repository / branch:** `/nas/Temp/repos/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Skills:** repository `task-execution`, `benchmarking`, `hardware-inventory`, and `docs-maintenance` procedures applied.
- **Tools:** SSH/SCP to `mkinney@192.168.0.203`, Python 3, Git, Ruff, and upstream llama.cpp source inspection at pinned revision `72a780e6a6b5e64aee96379f67765760003d7948`.
- **Finding:** the v4 adapter-arm cap probe for question 8533 used 4096/4096 completion tokens, returned no final content, and ended with `finish_reason=length` after 2423.463 seconds. It is diagnostic-only. CPU process utilization averaged 99.74% of the six-core allocation; peak RSS was 33,978,544 KiB. Monitored peak CPU temperature was 80°C. GPU0 remained at 0% with its existing allocation; GPU1 remained idle.
- **Change:** the runner now pins OpenAI-compatible `reasoning_effort=off`, records it in manifests/resume validation, and provides an all-arm direct-output preflight. Protocol v5 keeps a 4096-token cap and 8192 context and requires both the all-arm preflight and a fresh valid question 8533 probe before the full comparison.
- **Evidence:** [v4 cap report](2026-12-08-p0-19b-4096-cap-diagnostic.md), [v4 probe artifacts](evidence/2026-12-08-p0-19b-4096-cap-diagnostic/), [v5 protocol manifest](evidence/2026-12-08-p0-19b-cpu-protocol-v5.json).
- **Validation:** Ruff check/format, Python compilation, all 15 pilot unit tests, `make docs-check` (including six checker tests), JSON parsing and `git diff --check` pass. No full v5 run has started; no quality score is claimed. Production inference remains native C/NASM; Python provides only protocol orchestration, testing and evidence capture.
