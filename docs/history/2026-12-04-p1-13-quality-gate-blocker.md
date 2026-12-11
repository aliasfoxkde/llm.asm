# P1.13 — Quantization quality gate status

- **Date:** 2026-12-04
- **Task ID:** P1.13 (blocked; no acceptance claim)
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Agent/runtime:** Codex; exact runtime build unknown
- **Skills:** `task-execution`, `docs-maintenance`, `hardware-inventory`, `benchmarking` applied during this task sequence.
- **Tools:** repository file inventory, production `build/asm-llm`, existing Qwen3 baseline artifacts and evidence.
- **Finding:** The P0 inventory pins Inkling and the Pi adapter source metadata but records that neither base nor adapter weights are staged. In this checkout, the only real model artifact found is `build/p1-5e2-t5500/models/qwen3-0.6b-q8_0.asmbin`; it is a prior Qwen3 Q8 export, not a BF16/F16 source checkpoint. The corresponding tokenizer source and baseline evidence are recorded in the P0/P1 baseline files, but no BF16/F16 tensor reference is present. The existing one-chunk WikiText score and saved logits are Q8 baselines, not a Q4 comparison.
- **Current production smoke:** `build/asm-llm` loaded the Qwen3 Q8 export and `--model-info` reported `global_precision=Q8_0_F16_SCALE`. A deterministic 3-token prompt / 8-token greedy run completed at 22.46 decode tok/s on the current Fedora host. This short spot check is not a benchmark and does not characterize Q4 or Inkling. Raw output: [Q8 smoke](evidence/2026-12-04-p1-13-q8-smoke.txt).
- **Decision:** Keep P1.13 and dependent P1.14 blocked. Do not call a Q4 model re-quantized from Q8 a source-weight quality result: it would measure compounded Q8→Q4 error, not the intended BF16/F16→Q4 conversion. No Q4 real-model quality or throughput numbers are claimed.
- **Unblock condition / next atomic task:** Stage or authorize a revision-pinned BF16/F16 source checkpoint and matching tokenizer for a supported architecture. Record hashes and metadata, freeze numeric quality thresholds before running comparisons, then evaluate logits/cosine/KL, representative perplexity and task-level outcomes. Only after that gate passes should P1.14 benchmark Q8 versus Q4_0 on both CPU systems.
- **Evidence:** [P0 model/source inventory](2026-12-04-p0-source-hardware-model-baseline.md); [Qwen3 P0.11 CPU baseline](2026-12-04-p0-11-qwen3-cpu-baseline.md); [existing Q8 baseline evidence](evidence/2026-12-04-fedora-qwen3-06b-wikitext-ppl.txt), [Fedora manifest](evidence/2026-12-04-fedora-qwen3-06b-current-baseline.json), [T5500 manifest](evidence/2026-12-04-t5500-qwen3-06b-baseline-manifest.json).
