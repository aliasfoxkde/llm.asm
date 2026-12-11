# AI work record — P0.19f.5 Inkling GPU1 repeated reference

- **Date/time:** 2026-12-09 00:09–00:14 UTC
- **Task:** P0.19f.5; P0.7 live-state refresh
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `f0ea8aa`
- **End commit:** `cea5463` (`Record repeated Inkling GPU1 reference baseline`)
- **Agent/runtime:** Codex API session; runtime version unavailable
- **Skills:** `.agents/skills/hardware-inventory/SKILL.md`, `benchmarking/SKILL.md`, `task-execution/SKILL.md`, `docs-maintenance/SKILL.md` read and applied
- **Tools:** SSH to numeric IP `192.168.0.203`; `nvidia-smi`, `lspci`, `lscpu`, `free`, `dmidecode`, `flock`, `sha256sum`, upstream `llama-server`, `curl`, `ps`, `scp`, Git, Python 3.
- **Scope:** refresh live T5500 occupancy and produce three repeated bounded upstream Inkling IQ3_S requests on GPU1.
- **Files/artifacts:** [P0.19f.5 report](2026-12-09-inkling-gpu1-repeat.md) and [manifest/raw evidence](evidence/2026-12-09-inkling-gpu1-repeat/).
- **Tests:** the deterministic evidence validator and `python3 -m json.tool` passed; `make docs-check` passed its six tests and documentation checker; `git diff --check` passed. No code tests were applicable.
- **Measurements:** three normal-stop requests returned `2`; median decode 56.2024 tok/s (55.5365–56.5029). GPU1 sampled 149.98 W / 53°C / 95% / 10,529 MiB; it returned to 0 MiB and the lock was free after cleanup.
- **Decision:** GPU0 remains untouched because the hosted server still owns 14,889 MiB. GPU0 Inkling was not run. Prompt cache hit on later requests makes prefill non-comparable; report decode only as a repeated metric.
- **Evidence class:** measured/runtime-observed; source-verified for upstream llama.cpp commit and binary/model hashes.
- **Limitations/blockers:** upstream reference only, not `llm.asm`; P0.7 remains unresolved; no GPU0, sustained-load, quality, or full-model `llm.asm` claim.
- **Next task:** P0.7 — resolve physical/power-path qualification while continuing only explicitly bounded GPU1 work.
