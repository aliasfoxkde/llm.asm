# P2.13k context-1024 CPU/Volta parity evidence

This directory preserves one CPU and one UUID-pinned V100 GPU1 run using the fixed 567-token natural-text retrieval prompt from P5.7b. Both ran the Qwen3-0.6B Q8_0 `.asmbin` at context 1024 with greedy decoding.

- `manifest.json`: source/model identity, workload, timing, CPU use, parity, telemetry and limitations.
- `prompt.txt`: exact prompt; SHA-256 matches the existing P5.7b artifact.
- `cpu.log`, `gpu.log`, `cpu.time`, `gpu.time`: complete outputs and resource timings.
- `cpu-logits.bin`, `gpu-logits.bin`: 151,936 final prefill logits from each route.
- `gpu-before.csv`, `gpu-before-run.csv`, `gpu1-samples.json`, `gpu-telemetry.csv`, `gpu-after.csv`, `processes-after.csv`, `post-cleanup-check.txt`: GPU state, raw samples, and settled cleanup state.

Both runs returned `RIVER-4821` and token IDs `49,18793,12,19,23,17,16`; all logits were finite and closely matched. GPU1 telemetry reached 156.20 W while the configured limit remained 150 W. GPU1 returned to 0 MiB / 0% after cleanup; GPU0's hosted process remained untouched. This above-limit sample reinforces the open P0.7 gate. No further GPU load is implied or authorized by this evidence.
