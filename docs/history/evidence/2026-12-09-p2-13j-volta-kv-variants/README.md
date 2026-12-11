# P2.13j T5500 Volta KV8/KV16 validation

This evidence compares the current experimental Volta Qwen3 route with FP32, KV8 and KV16 cache layouts on T5500 GPU1. It includes a three-run interleaved matrix (three FP32 controls and six variant requests) and a preliminary three-run sweep for each variant (six more variant requests), all using the same fixed 22-token prompt at context 256.

- `manifest.json`: source/model identity, matched throughput, logits parity, telemetry and limits.
- `matched-*.log`, `.time`, `*-logits.bin`: paired interleaved FP32/KV8/KV16 samples.
- `kv8-*`, `kv16-*`: preliminary repeated variant samples.
- `fp32-gpu-reference-*`, `cpu6-*`: same-prompt FP32 and SAFE_CPU parity references.
- `kv-telemetry.csv`, `matched-telemetry.csv`, before/after snapshots and `t5500-post-run.txt`: sampled GPU1 and final idle/lock state.
- `asm-llm-gpu-volta-kv8`, `asm-llm-gpu-volta-kv16`, `gpu-kv8.o`, `gpu-kv16.o`, and `makefile-variant-targets.patch`: built variants, variant objects and reproducible Make target additions.
- `run-kv.sh`, `run-kv-matched.sh`, `artifact-sha256.txt`: execution commands and binary/object identities.

All twelve variant requests produced the same greedy token IDs as FP32 on this prompt. The matched matrix's KV16 max logit delta was `0.00960`; KV8's was `1.70848` with RMSE `0.40319`, despite identical greedy tokens. This is a single fixed prompt and does not establish broad KV8 quality or long-context behavior. At context 256, neither reduced latency versus the interleaved FP32 control. The result should not be used as a production KV precision recommendation.
