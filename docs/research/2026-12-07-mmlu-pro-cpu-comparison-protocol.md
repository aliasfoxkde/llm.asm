# P0.19b CPU-only MMLU-Pro comparison protocol

**Status (2026-12-08):** protocols v1–v6 are diagnostic-only. V6's all-arm preflight passed, but its adapter arm exhausted 4096 completion tokens on question 8533 after 2426.149 seconds, producing 8742 characters of final content despite an explicit one-letter instruction and native `reasoning_effort=off`. V7 applies a server-supported per-item GBNF grammar (`root ::= [A-{last available option}]`) so each response is exactly one available option letter, including preflight calls. This is a constrained-choice pilot, not a free-form instruction-following evaluation. It requires deterministic tests, a fresh all-arm preflight and the same adapter cap probe before the 100-item run. Results remain a zero-shot 100-item local comparison, not an official MMLU-Pro leaderboard result or a broad intelligence claim.

## Questions and systems

Use the same 100 test questions for three separate arms on the T5500 Xeon X5675:

1. User-selected ISTA Qwen4-35B-A3B GSQ-RCO IQ3_XXS, base.
2. The same Qwen4 model with the user's Pi-Agent v2 F16 LoRA at scale 1.0.
3. Inkling-2-Mini GSQ-RCO IQ3_S, base.

The primary quality comparison is Qwen4 base versus Inkling base. Qwen4+Pi-Agent is a separate adapter-effect arm; do not compare it as though Inkling had the same adapter. Disable MTP and all GPU layers in every arm. Run all arms with the same upstream llama.cpp server source revision and binary, no parallel requests, and one common CPU-only configuration. The selected source is commit `72a780e6a6b5e64aee96379f67765760003d7948` (`b12974`); its Qwen4 server binary was used for the already-passed P0.19f request checks. Before the full run, verify this exact binary loads the Inkling IQ3_S model and the Qwen4 adapter; stop and pin a new common source build if either load fails.

## Fixed input set

Use `TIGER-Lab/MMLU-Pro`, public `test` split, dataset revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`. Reuse the T5500's existing 100-item file selected by a category-balanced round-robin after per-category shuffles seeded with `20261205`; its SHA-256 is `e4e09750e7ab2c69054d6684de163c8fe9f136922e2eafc34bc941f3410ff75f`. The source Parquet hash is `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`; the producing script hash is `12520d0c1daa36409dd4d8c61f8ae68efe0ec4c369e1bb92955b728d7f9552f9`. The set contains 100 unique IDs and valid gold letters. It has up to ten options: 78 items have 10, 8 have 4, 2 have 6, 3 have 7, 3 have 8, and 6 have 9. Every gold letter refers to an option present in that item. The exact file hash, rather than re-sampling from a moving `main`, is the run-time input gate.

MMLU-Pro is designed as a more difficult, reasoning-focused multiple-choice benchmark with up to ten options. This local zero-shot subset deliberately uses a short single-letter answer prompt; results must be labeled as this local protocol, not compared directly with official few-shot/chain-of-thought scores. See the [official dataset revision](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be), [MMLU-Pro paper](https://arxiv.org/abs/2406.01574), and [official evaluation repository](https://github.com/TIGER-AI-Lab/MMLU-Pro).

## Request and scoring rules

For each item, submit the same user-message text to `/v1/chat/completions`, in this exact structure, including only options present in that item:

```text
Question: {question}
Options:
A. {option A}
...
{last available option}.
Choose the best option. Reply with exactly one capital letter and no explanation.
```

The option list ends at the last option supplied by that question (4–10 choices in this pinned set); do not synthesize missing choices.

Use each model's tokenizer and chat template from its pinned GGUF. Protocol v7 retains template-native effort values (`off` for both Qwen4 arms, `none` for Inkling) and sends a per-item GBNF grammar to the upstream chat-completion API: four-option questions use `root ::= [A-D]`, ten-option questions use `root ::= [A-J]`, and intermediate counts use the matching final letter. The pinned server's `server-common.cpp` accepts the `grammar` request field, and its schema defines the field as a GBNF grammar for constrained generation. This makes the response exactly one available answer letter and avoids relying on model instruction-following to meet a token cap. Set `temperature=0`, `top_p=1`, `seed=42`, `max_tokens=4096`, `stream=false`, `cache_prompt=false`, one active sequence, and a 3600-second request timeout. Use `n_ctx=8192`, F16 KV, batch/ubatch `512/128`, flash attention off, and no draft model. The server's per-model chat template is part of the inference path; record its raw metadata and hash for each arm. The runner pins per-arm reasoning mode, output grammar, context, token cap and timeout; resume rejects any settings change.

Before starting all 100 questions, run the all-arm constrained-output preflight, then the adapter-arm cap probe for question ID `8533`. V6's preflight passed, but its cap probe returned a 4096-token worked solution and no valid answer; see the failure report. Under v7 the warm-up prompt is multiple-choice and must return exactly one A–J letter. The cap probe is diagnostic and excluded from scoring; it must finish with `finish_reason=stop` and a syntactically valid single letter. Preserve all failed output and revise the protocol if the gate fails. Do not resume v3–v6 output under v7. Start the full run in a fresh directory only after both gates pass.

Accept a prediction only when the full returned text is exactly one option letter available for that item. The grammar constrains output; the local scorer independently verifies availability. Treat all other output as invalid and incorrect; preserve raw final/reasoning text and usage counters. Do not scan a reasoning response for a convenient letter. Report accuracy, valid-answer rate, category scores, paired item wins/losses, exact McNemar result, and paired-bootstrap 95% confidence interval for accuracy difference. Record per-request wall latency, server-reported prompt-evaluation duration, prompt/completion tokens, aggregate questions/s and generated tokens/s separately from quality. Because `stream=false`, this protocol does not report time-to-first-token. Report CPU utilization, peak RSS, model load time, CPU frequency and available thermal readings.

## CPU-only run controls

- T5500 at numeric IP `192.168.0.203`; six X5675 physical cores, six threads pinned to CPUs 0–5; `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- `CUDA_VISIBLE_DEVICES=` and `--n-gpu-layers 0`; no CUDA context, GPU lock, GPU1 workload, or change to the user's GPU0 server.
- Use one warm-up multiple-choice request per model with its pinned v7 zero-effort value and output grammar, excluded from the score. Record idle/load and GPU telemetry immediately before and after, without attributing GPU0 activity to this CPU run.
- Run the 100 items once per arm, in a fixed randomized arm order generated with seed `42`; save all prompts' IDs, raw responses, timing, usage, and per-question correctness. A failed/invalid response remains in the denominator. Do not cherry-pick retries.
- Compare model quality as paired outcomes on identical question IDs. Treat the set as a pilot: 100 questions have coarse resolution and cannot establish superiority across intelligence, instruction following, coding, long context, or all quality dimensions.

## Model and runtime pins

| Arm | Immutable identity |
|---|---|
| Qwen4 base | ISTA-DASLab revision `59927ab1c064e8e822557d052bc92023ec7e26c3`; IQ3_XXS shard SHA-256 `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`; paired BF16 n-gram SHA-256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |
| Qwen4 + Pi-Agent v2 | Same base plus James Arslan adapter revision `4cff14407f436e697b65262d7918591f6a84996f`; F16 LoRA SHA-256 `60e8210a52ea7fb179b1a6449bf54a0f45d83e1d7344539887be03f1e584826e`; scale `1.0` |
| Inkling base | ISTA-DASLab `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, revision `f0da1097633dd7c2f5733e4077cff861be122245`, SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` |

The Qwen4 adapter card recommends llama.cpp b12992 or newer; the already-tested b12974 engine registered the adapter and completed fixed requests, but broader adapter correctness remains unproven. The protocol therefore requires binary/model load smoke checks and records this version caveat. See [Qwen4 model readiness](2026-12-05-qwen4-model-target.md), [P0.19f baseline](../history/2026-12-07-qwen4-ista-pi-baseline.md), and [P0.11a Inkling reference](../history/2026-12-04-p0-11-inkling-reference-baseline.md).

## Acceptance and boundaries

P0.19b.1 is met when the exact dataset and model identities, request contract, CPU/GPU controls, scoring, uncertainty reporting and output artifacts are pinned. P0.19b.2 executes the three CPU arms and deterministic validation only after the v7 grammar preflight and adapter cap gate pass. Expanded GPU comparisons remain a separate blocked child until P0.7 reconciles T5500 PSU/carrier/power evidence; RTX evaluation remains blocked by P0.10. Protocol v7 constrains output syntax equally across arms; it does not change model, hardware or runtime configuration.
