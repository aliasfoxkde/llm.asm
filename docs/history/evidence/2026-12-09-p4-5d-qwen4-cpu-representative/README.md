# P4.5d Qwen4 representative CPU sweep artifacts

Five CPU-only thread settings were measured on T5500 with the pinned ISTA-DASLab Qwen4 model through upstream llama.cpp. The workload was 64 prompt tokens and 16 generated tokens, three repetitions, F16 KV, `-ngl 0`; CUDA visibility was empty.

- `run.sh`: exact remote runner and controls.
- `t*.jsonl`, `t*.meta`, `t*.pidstat`, `t*.stderr`: raw benchmark summaries, status/timing, process CPU/RSS samples and stderr per setting.
- `host-before.txt`, `host-after.txt`, `hosted-server-cpu.txt`: host and resident GPU0 service state.
- `gpu-before.csv`, `gpu-after.csv`, `processes-before.csv`, `processes-after.csv`: GPU isolation snapshots.
- `model-stat.txt`, `model-sha256.txt`, `model-companion.txt`: model shard identity; BF16 n-gram hash reused from earlier pinned validation.
- `runtime-version.txt`, `runtime-sha256.txt`, `runtime-source.txt`: runtime binary and source identity plus warmup-policy source evidence.
- `manifest.json`: deterministically reconstructed results, isolation checks and limitations.

All results are upstream-reference data and do not establish native `llm.asm` Qwen4 support.
