# AI work record — llama.cpp device visibility audit

- **Objective:** confirm the exact Qwen4 reference model/runtime state on T5500 while protecting GPU0.
- **Repository/branch:** aliasfoxkde/llm.asm, planning/inkling-cpu-quant-hybrid-autotune; started from commit 3957697.
- **Skills used:** hardware-inventory, benchmarking, and task-execution repository skills were read. Benchmark protocol, engineering practices, phase-0 checklist, hardware research and tool inventory were reviewed.
- **Read-only actions:** SSH to numeric IP 192.168.0.203; checked model files and symlink, prior artifact hashes, upstream llama.cpp commit/version, GPU inventory, lock availability, CPU/memory/temperature snapshot and running server process. The exact requested ISTA model and BF16 n-gram table are already staged and have a prior full-offload GPU1 smoke report.
- **Tool finding:** running upstream llama-bench --version with CUDA_VISIBLE_DEVICES unset caused ggml_cuda_init to enumerate both GPUs. It was a version query only; no model, inference or benchmark ran. A later passive snapshot showed the user's server as the only compute-app process and GPU1 idle. This usage is recorded so future commands always mask GPU0.
- **Changes:** added the tool behavior to docs/tools/inventory.md; preserved the raw output and passive snapshots; current-state memory/root README were already refreshed in commit 3957697.
- **Evidence:** [raw observation](evidence/2026-12-08-t5500-llama-device-enumeration.txt), [model GPU1 smoke](2026-12-08-qwen4-ista-gpu1-full-offload.md).
- **Validation:** make docs-check and git diff --check passed before commit.
