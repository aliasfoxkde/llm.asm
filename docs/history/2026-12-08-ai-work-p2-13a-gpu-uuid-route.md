# AI work record — UUID-pinned GPU route validation

- **Date/time:** 2026-12-08 10:38–10:43 UTC
- **Task IDs:** P2.13a; P2.13 follow-up
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `e0d811e`
- **Agent/runtime:** Codex; exact model version unknown
- **Skills:** `hardware-inventory`, `benchmarking`, `task-execution`, `docs-maintenance` under `.agents/skills/`; all four were read and applied.
- **Tools:** shell/Git, SSH to `192.168.0.203`, CUDA Driver API test harnesses, `nvidia-smi`, `flock`; official NVIDIA CUDA documentation via web search.
- **Change:** documented exact UUID selection for physical T5500 GPU1; added an atomic P2.13a task and route evidence. No kernel/source implementation changed because the existing filtered Driver API route was correct; the operational selector was made explicit and reboot-stable.
- **Tests:** Volta module JIT/export resolution passed; Q8 matvec, ternary DP4A matvec, ternary three-token batched matmul passed independent oracles; one-token Qwen3 inference passed with expected token `70293`.
- **Results:** visible device 0 resolved to CC7.0, PCI `0000:04:00.0`; GPU0 stayed at 14,855 MiB / 0%; GPU1 returned to 0 MiB / 0% after cooldown. One prefill timing is retained only as smoke metadata.
- **Evidence:** [route report](2026-12-08-p2-13a-gpu-uuid-route.md) and [raw evidence](evidence/2026-12-08-p2-13a-gpu-uuid-route/).
- **Limitations:** P2.13 remains partial; CPU pilot was active and throughput remains unmeasured in a quiet-host repeated run. RTX availability and P0.7 physical evidence gates are unchanged.
