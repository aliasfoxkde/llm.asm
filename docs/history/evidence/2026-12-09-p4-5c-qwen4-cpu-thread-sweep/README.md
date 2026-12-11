# P4.5c Qwen4 CPU decode thread sweep

This experiment uses the pinned ISTA-DASLab Qwen4 IQ3_XXS checkpoint with upstream llama.cpp, CPU-only, and `-ngl 0`. It measures three repetitions at thread counts 1, 2, 4, 6 and 12 with a one-token prompt and 16 generated tokens. The one-token prefill record is not representative of prompt throughput. CPU affinity is limited to the T5500's logical CPUs 0–11. GPU visibility is empty for every benchmark process.

- `run.sh`: exact remote command script.
- `host-before.txt`, `runtime-version.txt`, `runtime-sha256.txt`, `model-sha256.txt`: host, runtime and model identity.
- `t*.jsonl`, `t*.stderr`, `t*.meta`, `t*.pidstat`: raw measurements, stderr, timing and per-process utilization/RSS samples by thread count.
- `gpu-before.csv`, `gpu-after.csv`, `processes-after.csv`: GPU isolation and post-run state.
- `manifest.json`: summarized result and evidence limitations.

This is an upstream CPU tuning reference for the exact model, not `llm.asm` support. GPU state is recorded to prove GPU0 was not used and GPU1 remained idle. The first two aborted attempts are retained with their logs and are excluded from the successful sweep.
