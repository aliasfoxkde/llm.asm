# AI work record — P2.13c longer-prefill smoke

- **Date/time:** 2026-12-08 10:52–10:54 UTC
- **Task IDs:** P2.13c; P2.13 follow-up
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `602dd8e`
- **Agent/runtime:** Codex; exact model version unknown
- **Skills:** `hardware-inventory`, `benchmarking`, `task-execution`, `docs-maintenance` (read and applied during the GPU-route task).
- **Tools:** SSH to `192.168.0.203`, `flock`, `taskset`, `nvidia-smi`, T5500 V100 Driver API runtime.
- **Test:** one UUID-pinned 1,024-token synthetic prefill at context 2,048 plus one greedy decode. It completed and emitted token `38297`; no CPU oracle was used.
- **Observed timing:** 516.55 tok/s prefill; not a baseline because the CPU pilot shared SMT cores. One-token decode timing discarded.
- **Documentation follow-up:** synchronized `docs/TASKS.md` and `docs/ROADMAP.md` with the current UUID-pinned route, five-run determinism result, synthetic longer-prefill smoke, and still-open support gates.
- **Safety:** GPU0 unchanged; GPU1 returned idle after cooldown under the configured 150 W cap.
- **Evidence:** [report](2026-12-08-p2-13c-volta-long-prefill.md) and [metadata](evidence/2026-12-08-p2-13c-volta-long-prefill/).
