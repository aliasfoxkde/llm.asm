# P2.13i current-source T5500 refresh

This evidence records one SAFE_CPU run and three UUID-pinned GPU1 runs from current branch commit `2c770ee` on the same pinned Qwen3-0.6B Q8_0 model and fixed 22-token prompt.

- `manifest.json`: source, model, hardware, timings, parity and limits.
- `cpu6.log`, `cpu6.time`, `cpu6-logits.bin`: six-thread SAFE_CPU result.
- `gpu-1..3.log`, `.time`, `*-logits.bin`: three Volta GPU1 repetitions.
- `gpu-before.csv`, `gpu-telemetry.csv`, `gpu-after.csv`, `t5500-post-run.txt`: route, 100 ms samples, cooldown and lock release.
- `asm-llm-safe.bin`, `asm-llm-gpu-volta.bin`, `source-archive.tar.gz`, `build-artifacts.tar.gz`: exact tested artifacts and source subset.
- `run-gpu.sh`: lock-held execution wrapper.

GPU0 was hidden from the project process and remained owned by its preexisting hosted service. The short run does not close P0.7 or claim Qwen4/Inkling support.
