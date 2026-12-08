# AI work record — P0.19b per-template zero-effort protocol v6

- **Date:** 2026-12-08.
- **Task:** P0.19b.2 — correct the v5 all-arm preflight mismatch.
- **Repository / branch:** `/nas/Temp/repos/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Skills:** repository `task-execution`, `benchmarking`, `hardware-inventory`, and `docs-maintenance` procedures applied.
- **Tools:** SSH/SCP to `mkinney@192.168.0.203`, Python 3, upstream llama.cpp source inspection at pinned revision `72a780e6a6b5e64aee96379f67765760003d7948`, Git, Ruff.
- **Finding:** v5 preflight returned final content for all three arms, but only Qwen4 honored `reasoning_effort=off`. The Inkling template does not read `enable_thinking`; with `off` absent from its advertised values, the server removed the template effort field and the template defaulted to 0.9. Inkling emitted 131 reasoning characters in its 52-token warm-up response. The preflight stopped before scoring.
- **Change:** runner request settings now pin Qwen4 base/adapter to `off` and Inkling to its native `none` value, whose pinned template maps to numeric effort 0.0. The all-arm preflight accepts completed final content and records reasoning-channel size rather than requiring every model to have an empty reasoning field. Protocol v6 requires that preflight and the question 8533 adapter cap probe.
- **Evidence:** [v5 preflight diagnostic](2026-12-08-p0-19b-reasoning-mode-preflight-v5.md), [raw properties/warm-ups](evidence/2026-12-08-p0-19b-reasoning-mode-preflight-v5/), [v6 protocol manifest](evidence/2026-12-08-p0-19b-cpu-protocol-v6.json).
- **Validation:** Ruff check/format, Python compilation, all 15 pilot unit tests, `make docs-check` (including six checker tests), protocol hash and `git diff --check` pass. No v6 remote run has started; no quality score is claimed. Python remains orchestration only; inference kernels remain native C/NASM.
