# P0.19f.1 — Official ISTA Qwen4 IQ3_XXS full GPU1 smoke

**Captured:** 2026-12-08 UTC  
**Host:** Dell Precision T5500 at `192.168.0.203`  
**Result:** full-offload model load and deterministic chat request passed on physical GPU1 using the upstream llama.cpp reference. This is not an `llm.asm` Qwen4 route or a quiet-host performance baseline.

## Setup

- Model: ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, immutable revision `59927ab1c064e8e822557d052bc92023ec7e26c3`; the existing P0.19f payload manifest records SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`.
- Paired shared n-gram shard: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` resolves to `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`; P0.19f records SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`.
- Runtime: upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948`, binary SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`.
- Device selection: `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d`, GPU1 UUID, with `-ngl all -sm none`, context 512, batch 128, ubatch 64, one CPU thread and one server slot. The shared GPU lock was held. GPU0 was not exposed to the process.
- The six-core CPU MMLU-Pro pilot was still running on CPUs 0–5. These timings therefore have CPU contention and are reported as a functional smoke only.

## Result

The server loaded and became healthy. The OpenAI-compatible chat request asked for `19 + 23` at temperature 0 and seed 42. The model returned `42` with `finish_reason=stop` (15 completion tokens, 37 prompt tokens).

| Metric | Observed |
|---|---:|
| Prompt processing | 51.40 tokens/s |
| Decode | 33.51 tokens/s |
| Server request time | 1.138 s |
| GPU memory peak (10 one-second samples) | 13,941 MiB |
| GPU utilization peak | 80% |
| GPU temperature peak | 54 °C |
| GPU power peak | 96.58 W |

GPU1 returned to 0 MiB and 0% after server shutdown; the final sampled temperature was 53 °C and power 60.63 W, so it had not yet returned to the 43 °C / 25.92 W initial idle sample at capture time. GPU0 remained at its pre-existing 14,855 MiB allocation and 0% utilization. The configured power cap was not changed. The first exploratory request used an eight-token output cap and stopped inside reasoning without an answer; the recorded passing request raised the cap to 64 and disabled reasoning preservation.

Raw response, full server log and one-second telemetry are in [evidence](evidence/2026-12-08-qwen4-ista-gpu1-full-offload/). The server log and telemetry show a load/run/shutdown cycle; `-ngl all` was requested and peak GPU allocation was 13,941 MiB. No sustained test, power sweep, adapter test, quality evaluation or `llm.asm` inference was performed.

## Boundary

This establishes that the official ISTA IQ3_XXS artifact plus its BF16 n-gram shard can run on the T5500 V100 GPU1 with a tiny context and one request. It does not establish full-context viability, production throughput, adapter correctness on GPU, or Qwen4 support in `llm.asm`. The active CPU pilot makes the observed token rates unsuitable as an isolated GPU performance baseline. The separate P0.7 physical/power reconciliation gate remains open for sustained or multi-GPU testing.

The model card describes this as a 35B sparse MoE with 3B active parameters, an additional 20B n-gram embedding, and a 1M-token context. Its published quantization and quality figures are publisher claims, not measurements in this report: [ISTA-DASLab model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
