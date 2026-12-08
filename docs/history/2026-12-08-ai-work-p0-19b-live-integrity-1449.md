# AI work record — P0.19b live integrity refresh, 14:49 UTC

- **Task:** Preserve the active P0.19b pilot's integrity/resource state without scoring or altering the run.
- **Repository/branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`.
- **Skills:** `docs-maintenance`, `hardware-inventory`, `benchmarking`.
- **Tools:** SSH to T5500 numeric IP `192.168.0.203`, the pinned remote integrity auditor, `ps`, `taskset`, `nvidia-smi`, `scp`, Git, and repository documentation checks.
- **Result:** Qwen4 base 100/100, Qwen4+Pi-Agent v2 100/100 and Inkling 37/100; all 237 observed rows passed integrity. Runner/dataset hashes match. No score or aggregate was produced.
- **Resource state:** Runner PID 442520 and its Inkling server PID 530831 remained live on CPUs 0–5. Server RSS was 16,419,924 KiB at 598% sampled CPU with `--n-gpu-layers 0`. GPU0 was untouched; GPU1 was idle.
- **Evidence:** [integrity report](2026-12-08-p0-19b-live-integrity-1449.md), [auditor JSON](evidence/2026-12-08-p0-19b-live-audit-144924Z.json), [resource capture](evidence/2026-12-08-p0-19b-live-resources-144924Z.txt).
