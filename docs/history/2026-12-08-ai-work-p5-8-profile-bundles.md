# AI work record — P5.8 profile bundles

- **Activity:** resumed the existing P5 configuration roadmap in the designated worktree and branch; reviewed the phase checklist, runtime recommendation contracts and test fixtures; confirmed no local `nvidia-smi` binary and queried the T5500 by its numeric IP for passive device availability only. GPU0 remained occupied; no GPU workload was started.
- **Skills:** applied repository `task-execution`, `benchmarking` and `docs-maintenance` guidance available to this client.
- **Implementation:** added provenance-bound profile bundle export/import, embedded raw calibration captures, canonical digests, schema contracts, import-time fingerprint/artifact/capability checks, CLI round trip tests, Make integration and task/history/feature documentation.
- **Validation:** P5 bundle tests pass; `make test-runtime-config`, `make docs-check`, Ruff, Mypy, Python compilation, JSON schema meta-validation and `git diff --check` pass. No inference or performance benchmark was run for this offline task.
- **GPU0 question:** Inkling has not been run on GPU0. Current passive snapshot: GPU0 14,889 MiB, 0% utilization and 44.46 W; GPU1 0 MiB, 0% and 25.46 W. Historical Inkling GPU1 numbers are in the linked smoke report; those are upstream llama.cpp numbers, not llm.asm runtime results.
