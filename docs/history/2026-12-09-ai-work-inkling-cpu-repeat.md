# AI work record — P0.19f.6 Inkling CPU repeated reference

- **Date/time:** 2026-12-09 00:22–00:28 UTC
- **Task:** P0.19f.6
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `b50567c`
- **End commit:** `f7b5dc2` (`Record repeated Inkling CPU reference baseline`)
- **Agent/runtime:** Codex API session; runtime version unavailable
- **Skills:** `.agents/skills/benchmarking/SKILL.md`, `task-execution/SKILL.md`, `hardware-inventory/SKILL.md`, `docs-maintenance/SKILL.md` read/applied
- **Tools:** SSH to `192.168.0.203`; upstream `llama-server`; `curl`, `ps`, `nvidia-smi`, `flock`, `sha256sum`, `scp`, Git, Python 3. The remote host did not have `rg`; a targeted `grep -R` source lookup confirmed the upstream server's `cache_prompt` and slot-cache interfaces.
- **Scope:** matched short CPU-only reference for the pinned Inkling IQ3_S artifact and prompt used by the GPU1 reference.
- **Files/artifacts:** [report](2026-12-09-inkling-cpu-repeat.md) and [manifest/raw logs](evidence/2026-12-09-inkling-cpu-repeat/).
- **Tests:** the corrected response/telemetry evidence verifier and `python3 -m json.tool` passed. An initial ad hoc verifier failed because its CSV column indexes were wrong; the corrected check parsed all 526 GPU telemetry rows and verified responses, hashes, medians, isolation and lock recovery. `make docs-check` passed its six tests and documentation checker; `git diff --check` passed. No code tests were applicable.
- **Measurements:** six-thread CPU medians: 1.325883 prefill / 1.148306 decode tok/s; three requests returned `2` and stopped normally. CPU process median/max were 587%/592%, peak RSS 11.35 GiB. Both GPUs remained unused and GPU0's server was unchanged.
- **Evidence class:** measured/runtime-observed; source-verified for pinned upstream source and model/binary hashes.
- **Limitations/blockers:** upstream only; affinity unpinned; outer wrapper returned 1 during telemetry shutdown after all requests passed; GPU0 occupied; P0.7 unresolved.
- **Next task:** P0.7 physical/power-path qualification, while continuing separate safe tasks that do not require GPU0 or sustained load.
