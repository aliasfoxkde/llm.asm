# P4.14 — Qwen4 DFlash2 reference-runtime compatibility and GPU1 smoke

**Captured:** 2026-12-09 UTC

**Repository branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`

**Status:** upstream compatibility and bounded measurements demonstrated; P4.14 remains open.

## Result

The exact ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS target and RadixArk Qwen4 DFlash2 draft run together through an isolated upstream `llama.cpp` server on T5500 GPU1. The server loaded the Q4_0 and Q8_0 draft files, attached five target-layer inputs, initialized DFlash2 with block size 8, and returned HTTP 200 completions. GPU0's hosted service was not exposed to the test and remained running.

For the fixed 17-token prompt and 96-token greedy completion, target-only warm decode measured 75.08 tok/s median over two repeats. Q4_0 DFlash2 at `n_max=7` measured 138.96 tok/s median over two matching warm repeats, a 1.85x ratio for this single workload. Both draft runs accepted 78 of 115 proposed tokens, and all three Q4_0/7 responses matched the target-only response exactly. This is a promising upstream result, not an `llm.asm` speedup or production recommendation.

The bounded sweep found Q4_0/3 at 132.83 tok/s with exact response-text parity, Q4_0/5 at 93.03 tok/s with a response-text divergence, and Q8_0/7 at 119.69 tok/s with exact parity. Q4_0/5 diverged at character 157; the visible diff includes a blank-line formatting change in the truncated response. It is not accepted as quality-equivalent by this deterministic check. These are one-run exploratory candidates; the two Q4_0/7 and target-only warm repeats are the only repeated comparison.

## Source and model contract

- Target: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), IQ3_XXS revision `59927ab1c064e8e822557d052bc92023ec7e26c3`. The first shard is 15,537,914,144 bytes, SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`; the linked BF16 n-gram sidecar is 40,960,917,696 bytes, SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`.
- Draft: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Its published contract uses a Qwen4-35B-A3B target, five selected target-layer features, and an eight-token block (one anchor plus up to seven proposals). The server reported `block_size=8` and `n_extract=5`. The reference model card's target/runtime pairing differs from this T5500 test, so this run is direct compatibility evidence for the staged artifacts, not confirmation of every published serving configuration.
- Draft GGUFs: Q4_0, 233,587,200 bytes, SHA-256 `32294ff22571e38999775ff497a012cf0417a8bf37118ec6600f5282ca1a8a23`; Q8_0, 431,112,704 bytes, SHA-256 `7324829eba5ab1333fa07cb31a3321dadd72b5a0968058c4c39855bf6ad5247f`.
- Reference source: isolated upstream [llama.cpp DFlash2 Qwen4 PR #33695](https://github.com/ggml-org/llama.cpp/pull/33695), source commit `a659fb2e6456dc0390f723425e8516f10fdd5a1f`. The Release server binary SHA-256 is `ededd98624755a9efa173f7b5799634e3b5b1d2f3ec545abc2f0ae43a5e52e1a`; build used CUDA 12.9 and `sm_70-real`. This checkout is under the T5500 scratch directory and is not a project dependency.
- The open upstream PR's published test uses a different target quantization and GPU. Its throughput/acceptance results were not used as measurements for this target/V100 pairing.

## Method

Each request used `/completion`, prompt `Here is a quick sort implementation in C++. Just code, no comments:\n\n#include`, 17 prompt tokens, 96 predicted tokens, temperature 0, seed 42, prompt cache disabled, one server slot, six threads, context 1024, batch/microbatch 128, target/draft full offload requested, and Flash Attention enabled. Target-only and Q4_0/7 were each measured three times total; the first target-only run was cold and excluded from the warm median. Draft quantization and `n_max` variants were exploratory single runs.

The GPU lock `/home/mkinney/LLM/.gpu.lock` was held for every server run. `CUDA_VISIBLE_DEVICES` contained only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`; it appeared as CUDA device 0 inside the test process. GPU0 UUID `GPU-cdc2564a-ac60-dcd0-0664-580086167182` remained hidden. The pre-existing GPU0 server PID 1164 stayed allocated at 14,889 MiB and was not stopped or queried through.

An initial `llama-cli` attempt was invalid: this revision creates the speculative context in `llama-server`; the CLI emitted a `ctx_other` initialization error and continued with target-only output. Its timing is excluded. The server logs below show draft loading and `speculative decoding context initialized`; response metadata names `draft-dflash2`, and request/server statistics report accepted draft tokens. The `ctx_other` line printed during server model-fit estimation is explicitly labeled by upstream as a normal warning; server initialization then succeeded.

## Measurements

| Configuration | Decode tok/s | Draft accepted/generated | Text matches target | GPU1 peak MiB | Sampled power peak | Peak temperature |
| --- | ---: | ---: |:---:| ---: | ---: | ---: |
| Target only, cold | 42.22 | — | yes | 13,953 | 127.13 W | 51 C |
| Target only, warm repeats | 75.27, 74.89 (median 75.08) | — | yes | 13,953 | 143.34 W | 56 C |
| DFlash2 Q4_0, `n_max=7`, initial | 101.59 | 78/115 | yes | 14,313 | 145.99 W | 50 C |
| DFlash2 Q4_0, `n_max=7`, warm repeats | 139.56, 138.36 (median 138.96) | 78/115 each | yes | 14,339 | **154.67 W** | 54 C |
| DFlash2 Q4_0, `n_max=3` | 132.83 | 70/75 | yes | 14,323 | 127.78 W | 55 C |
| DFlash2 Q4_0, `n_max=5` | 93.03 | 75/100 | **no** | 14,331 | 122.00 W | 57 C |
| DFlash2 Q8_0, `n_max=7` | 119.69 | 78/115 | yes | 14,519 | **154.78 W** | 57 C |

For the Q4_0/7 warm pair, target-only median was 75.08 tok/s and DFlash2 median was 138.96 tok/s. The completion content strings were byte-identical. The Q4_0/5 output diverged after a 157-character common prefix and was slower; this candidate fails exact response-text parity for the fixed prompt. Q8_0/7 matched the target response but was slower than Q4_0/7 in its single exploratory run.

Telemetry sampled the 150 W configured GPU power cap. Samples reached 154.67 W for Q4_0/7 and 154.78 W for Q8_0/7. No power-limit or clocks were changed. This does not establish the physical electrical ceiling or clear P0.7; further sustained or stress benchmarking remains gated. GPU1 returned to 0 MiB after each server shutdown. CPU utilization and host RSS were not sampled during these server requests.

## Acceptance and limits

This report verifies that the staged target/draft pair can execute in the upstream reference runtime on V100 GPU1, and records matched net decode throughput, draft acceptance, exact response-text parity for a fixed greedy prompt, memory, and sampled power. It does **not** establish broad quality parity, multi-prompt acceptance distributions, CPU placement or host-memory requirements, multi-session throughput, or integration into `llm.asm`. The single Q4_0/5 text divergence is retained as a candidate-specific failure rather than hidden by its acceptance count.

P4.14 remains open. Before adding this route to `llm.asm`, the project still needs a model-derived quality suite, repeated matched runs across representative code and prose prompts, acceptance/net-throughput measurements for selected draft settings, a safe memory/host-resource report, and a passed P0.7 gate. No kernel rewrite or scheduler change is authorized by this reference experiment.

## Evidence

- [Machine-readable manifest and all nine request summaries](evidence/2026-12-09-p4-14-qwen4-dflash2/manifest.json)
- [Raw upstream server logs, responses and one-second GPU telemetry](evidence/2026-12-09-p4-14-qwen4-dflash2/)
- [Prior Qwen4 model/server smoke](2026-12-09-qwen4-ista-gpu1-chat-smoke.md)
- [DFlash2 source research in the upstream PR](https://github.com/ggml-org/llama.cpp/pull/33695)
