# Q-07: Qwen4 text-only logits reference baseline

**Date:** 2026-12-21
**Task:** Q-07 (Reproduce Qwen4 text-only logits with reference engine)
**Prerequisites:** Q-03–Q-06 complete (architecture mapping)
**Status:** Reference baseline captured

## Model and environment

- **Model:** ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS (2 shards, 15GB + 35GB)
- **Engine:** Upstream llama.cpp (llama-server, build b1-72a780e)
- **Host:** T5500 (192.168.0.203), Intel Xeon X5675, 6 threads
- **Backend:** CPU-only (`-ngl 0`) due to model size exceeding single V100 VRAM
- **Context:** 512 tokens, batch 128, ubatch 128

## Reference inference

**Prompt:** "What is 2+2?"

**Response:**
- **Content:** "2 + 2 = 4."
- **Reasoning:** "The user asks a simple question: \"What is 2+2?\" The answer is 4. I should just answer directly and concisely."
- **Prompt tokens:** 29
- **Completion tokens:** 41 (including reasoning)
- **Prompt speed:** 1.97 tok/s
- **Decode speed:** 1.42 tok/s

## Logits reference

Captured top-5 logprobs for all 41 generated tokens. First token:
- **Token ID:** 760 ("The")
- **Logprob:** -0.00013328486238606274
- **Top alternatives:** "Simple" (-9.55), "用户" (-12.15), " The" (-12.25)

Full logprobs saved to `/tmp/q07-reference.json` on T5500.

## Limitations

1. **CPU-only execution:** Model requires ~50GB VRAM for full offload; single V100 (16GB) insufficient. CPU baseline establishes correctness reference, not performance.
2. **Single prompt:** One representative prompt captured; broader quality evaluation requires multiple prompts and metrics.
3. **Upstream engine:** This is upstream llama.cpp evidence, not `llm.asm` runtime support.
4. **No GPU parity:** GPU logits parity requires a model/runtime that fits in VRAM or multi-GPU partitioning (blocked by P0.7).

## Next steps

- Q-08: Inventory official Engram BF16/Q8_0/Q5_1/IQ4_NL artifacts
- Q-09: Load native Engram sidecar without changing base weights
- Broader Qwen4 quality evaluation with multiple prompts and metrics

## Evidence

- Raw inference output: `/tmp/q07-reference.json` on T5500
- Server logs: `/tmp/q07-server.log` on T5500
- Model manifest: `docs/history/evidence/2026-12-20-p2-02-qwen4-ista-artifact-manifest.json`
