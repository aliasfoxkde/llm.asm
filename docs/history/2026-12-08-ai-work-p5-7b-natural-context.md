# AI work record — P5.7b.5 natural-text retrieval

- **Activity:** continued Phase 5 workload evidence on the user-authorized T5500 GPU1. Checked current device state before the run; GPU0 was occupied by the hosted service and GPU1 was idle.
- **Skills:** applied repository `benchmarking`, `hardware-inventory`, `task-execution` and `docs-maintenance` procedures.
- **Implementation:** added a reproducible lock-held runner, a 567-token controlled natural-text retrieval prompt, CPU/GPU1 raw timing/output/resource captures, telemetry and before/after device snapshots. Extended deterministic evidence tests and updated Phase 5 task/history records.
- **Result:** three runs per backend returned `RIVER-4821` exactly. CPU five-thread medians were 4.63 tok/s prefill, 2.91 tok/s decode and 124.66 s process wall time; GPU1 medians were 525.57/370.67 tok/s and 1.49 s.
- **Isolation/safety:** GPU1 sampled at 138 W maximum against 150 W and returned to 0 MiB. GPU0 PID 1164 retained 14,889 MiB before/after and was not exposed or modified.
- **Limits:** one controlled retrieval prompt on Qwen3-0.6B only. This is not broad quality, full model support, Inkling/Qwen4, server scheduling, sustained or dual-GPU evidence. P5.7b remains open.
- **Validation:** `make test-p5-7b-workload-evidence`, `make docs-check`, shell syntax check, Python compilation and `git diff --check` pass.
