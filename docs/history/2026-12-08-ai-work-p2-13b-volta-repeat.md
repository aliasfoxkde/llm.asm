# AI work record — P2.13b Volta repeat

- **Date/time:** 2026-12-08 10:43–10:44 UTC
- **Task IDs:** P2.13b; P2.13 follow-up
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `d56c47f`
- **Agent/runtime:** Codex; exact model version unknown
- **Skills:** `hardware-inventory`, `benchmarking`, `task-execution`, `docs-maintenance` (read and applied in the parent GPU-route task).
- **Tools:** SSH to `192.168.0.203`, `flock`, `taskset`, `nvidia-smi`, current Volta binary.
- **Tests:** five fixed-workload Qwen3 GPU1 requests completed; all produced the same eight token IDs. Post-cooldown GPU1 returned to 0 MiB / 0%; GPU0 remained unchanged.
- **Measurements:** prefill 521.56–569.78 tok/s; decode 466.68–484.40 tok/s. Not a baseline because the active CPU pilot occupied SMT sibling CPUs.
- **Evidence:** [repeat report](2026-12-08-p2-13b-volta-repeat.md) and [raw results](evidence/2026-12-08-p2-13b-volta-repeat/).
- **Limitations:** one prompt/model only; no broad reliability/quality matrix, quiet-host timing, long-context, KV-format, ternary full-model, RTX, or multi-GPU coverage.
