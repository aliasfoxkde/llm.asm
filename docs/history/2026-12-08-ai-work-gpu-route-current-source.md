# AI work record — current-source GPU route audit

- **Date/time:** 2026-12-08 09:46–09:50 UTC
- **Task IDs:** P2.13 follow-up
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `52d20dd6e0d630c5b078e019f019f3c354e0cacb`
- **End commit:** `2d03c46` (`docs(gpu): validate current-source Volta route`)
- **Agent/runtime:** Codex; exact model version unknown
- **Skills:** `hardware-inventory`, `benchmarking`, `task-execution`, `docs-maintenance` under `.agents/skills/`; all four were read and applied.
- **Tools:** shell/Git/Make/NASM; SSH to `192.168.0.203`; `nvidia-smi`, `ld`, `ldd`, `taskset`, `flock`; no GPU0 selection.
- **Scope:** audit current-source CC7 Volta build/link/device selection and run bounded regression on GPU1.
- **Files/artifacts:** [route report](2026-12-08-gpu-route-current-source-validation.md), [machine-readable manifest and command summary](evidence/2026-12-08-gpu-route-current-source/).
- **Tests:** `make test-volta-ptx-extraction` passed (5 + 3 tests); all current Volta host objects assembled; exact objects linked against T5500 driver; current-source one-token model run passed; Q8, ternary matvec and batched matmul oracle checks passed.
- **Measurements:** one-run prefill 547.07 tok/s; decode one-token timing discarded as a baseline. GPU1 returned idle; GPU0 unchanged.
- **Decisions:** P2.13 remains partial; current bounded run confirms route operation but does not meet repeated/quiet-host reliability criteria.
- **Evidence class:** test-verified, source-pinned, runtime-observed, measured.
- **Limitations/blockers:** local machine lacks `libcuda.so.1`; target-side linking was required. P0.7, P0.10, and active CPU pilot continue to gate broader GPU work.
- **Next task:** P0.19b.2 pilot completion/status refresh; then repeat P2.9 quiet-host throughput when pilot releases CPU siblings.
