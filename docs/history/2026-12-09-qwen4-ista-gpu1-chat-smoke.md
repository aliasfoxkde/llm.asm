# P0.19f.7 — Qwen4 ISTA IQ3_XXS GPU1 chat smoke

**Captured:** 2026-12-09 UTC; **Host:** Dell Precision T5500 at `192.168.0.203`.
**Result:** the exact staged ISTA Qwen4 IQ3_XXS artifact loaded in upstream llama.cpp on the isolated V100 GPU1 and served deterministic chat completions. This proves the reference runtime can run the model on this machine; it is not Qwen4 support in `llm.asm`.

## Runtime and model identity

- Model: [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), IQ3_XXS revision `59927ab1c064e8e822557d052bc92023ec7e26c3`. The 15,537,914,144-byte first shard SHA-256 is `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`; its sibling link resolves to the 40,960,917,696-byte BF16 n-gram shard (SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`). Both hashes were previously checked against the pinned Hub artifacts; the corresponding P0.19f.4 evidence is linked below.
- The model card describes 35B total / 3B active parameters, 40 hybrid-attention layers, 256 routed experts with eight active per token, and a separate 20.5B-parameter n-gram table. These features are part of the target workload; this smoke only validates ordinary text generation.
- Runtime: upstream llama.cpp source commit `72a780e6a6b5e64aee96379f67765760003d7948`, version `1.1.0-dev (build 1, commit 72a780e)`, server binary SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`.
- Request settings: one server slot, context 512, batch/microbatch 128, six inference threads, all layers requested on GPU (`-ngl 99`), temperature 0, seed 42, reasoning effort off. The shared `/home/mkinney/LLM/.gpu.lock` was held; `CUDA_VISIBLE_DEVICES` exposed only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`.
- This run used the base checkpoint and n-gram table. Pi-Agent LoRA, MTP speculative decoding, vision projector and image input were not enabled.

## Results

The OpenAI-compatible endpoint returned HTTP 200 for all requests. A semantic smoke asking for the four seasons returned `Spring, Summer, Autumn, Winter` with normal stop. Four fixed 50-token prompt / 128-token generation requests produced byte-identical completion text (same SHA-256); the measured cold decode was 72.51 tok/s. The three warm repeats measured 73.92, 73.88 and 73.75 tok/s, median **73.88 tok/s**. The cold 50-token prefill was 102.51 tok/s. The 128-token responses intentionally hit the requested generation limit, so they test deterministic decoding rather than completion of the numbered-list instruction.

This short chat workload is not directly comparable with the existing `llama-bench` 512-prompt / 128-generation reference: P0.19f.4 measured 218.80 prompt and 32.27 decode tok/s across three repeats with prompt caching disabled, different batch settings and taskset pinning. Use that report for the established throughput baseline; this run proves the live chat API and records a distinct server configuration.

The server thread pool used six threads on the six-core / twelve-logical-CPU Xeon X5675. A 10-second `/proc` sample spanning three additional requests averaged 0.57 CPU cores (4.78% of 12 logical CPUs) and peaked at 1.04 cores. It includes short idle gaps between requests. The complete sample is preserved with the raw evidence.

Thirty-four one-second GPU1 telemetry samples peaked at 13,961 MiB framebuffer, 93% SM, 62°C GPU / 55°C memory, and 155 W instantaneous power draw. The configured and requested limit remained 150 W; `pviol` and `tviol` were zero in the maximum-power sample. Because the instantaneous sample exceeded the configured number and P0.7 still lacks physical PSU/carrier/power-path qualification, this report does not claim a hard electrical ceiling or clear the P0.7 gate. GPU1 returned to 0 MiB / 0% after shutdown. The pre-existing GPU0 server stayed at 14,889 MiB and 0% before and after, and was never visible to the test. The lock-release check passed.

## Scope

The T5500 can run this ISTA checkpoint through the installed upstream runtime on one V100. It does **not** run through `llm.asm`: Qwen4 model graph loading, Gated DeltaNet and sparse attention, 256-expert routing, the 20B n-gram integration, adapters, MTP, vision and long-context behavior remain unimplemented or unvalidated in this project. The upstream server logged 30 ignored `blk.40.*` tensors; MTP speculative decoding was disabled, and MTP behavior was not validated. No kernel rewrite or production profile was attempted.

## Evidence

- [Machine-readable run manifest](evidence/2026-12-09-qwen4-ista-gpu1-chat-smoke/manifest.json)
- [OpenAI-compatible responses, server startup log, process/runtime fingerprints and telemetry](evidence/2026-12-09-qwen4-ista-gpu1-chat-smoke/). Trailing column-padding whitespace was removed from captured text logs; recorded values are unchanged.
- [Earlier repeated Qwen4 GPU1 throughput baseline](2026-12-08-qwen4-ista-gpu1-benchmark.md) and its [raw evidence](evidence/2026-12-08-qwen4-gpu1-benchmark/)
- [ISTA Qwen4 model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
