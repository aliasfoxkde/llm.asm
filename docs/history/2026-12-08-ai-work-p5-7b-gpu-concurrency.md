# AI work record — P5.7b.4 GPU request concurrency

- **Activity:** continued the P5.7b workload evidence task on the user-authorized T5500 GPU1. Checked the live inventory before launch; GPU0 was occupied by the existing hosted Qwen4 server and GPU1 was idle.
- **Skills:** applied repository `benchmarking`, `hardware-inventory`, `task-execution` and `docs-maintenance` procedures.
- **Implementation:** added a lock-held runner that checks GPU1 is idle, selects GPU1 by UUID, captures before/after inventory and dmon telemetry, and compares three serial versus concurrent two-process request pairs. Added evidence checks and updated the phase checklist/history.
- **Result:** all twelve requests exited successfully with identical expected coding output. Median pair wall time was 0.859 s serial and 0.714 s concurrent; aggregate throughput was 32.59 versus 39.23 output tokens/s (1.204×). Median per-request wall time increased from 0.420 s to 0.690 s.
- **Isolation/safety:** GPU0 UUID was absent from CUDA visibility, and its before/after inventory and process allocation were identical. GPU1 sampled at 139 W maximum against the configured 150 W limit and returned to 0 MiB. This does not resolve the historical 188 W observation.
- **Limits:** three short Qwen3 pairs only; process startup is included; no server batching, Inkling/Qwen4 runtime or scheduler claim. P5.7b remains open.
- **Validation:** `make test-p5-7b-workload-evidence`, shell syntax check, documentation check and `git diff --check` pass.
