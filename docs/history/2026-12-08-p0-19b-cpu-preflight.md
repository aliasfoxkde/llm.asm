# P0.19b.2 — CPU quality-pilot runtime preflight

**Captured:** 2026-12-08 00:49 UTC  
**Host:** Dell Precision T5500, `192.168.0.203`  
**Status:** shared llama.cpp binary loaded all three pinned model configurations on CPU; 100-item scoring has not started.

## Runtime and artifact checks

The exact upstream server at `/home/mkinney/repos/llama-qwen4-test/build/bin/llama-server` identified as commit `72a780e` and SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`. This is the pinned `b12974` build.

All checks ran with `CUDA_VISIBLE_DEVICES` empty, zero GPU layers, CPUs 0–5, six generation/batch threads, context 4096, batch/ubatch 512/128, F16 KV, flash attention off and one sequence. The existing GPU0 model server (PID 1164) was left running and untouched.

| Configuration | Result |
|---|---|
| ISTA Qwen4-35B-A3B IQ3_XXS base | Loaded; HTTP 200; arithmetic response content `2`; 32 output tokens; response reached its token limit. |
| Same Qwen4 plus Pi-Agent v2 LoRA | Loaded; `/lora-adapters` reported the pinned adapter at scale 1.0; HTTP 200; response content `2`; 32 output tokens. |
| Inkling-2-Mini IQ3_S | Loaded; HTTP 200. At an 8-token cap it returned no visible final content; an excluded 64-token arithmetic warm-up returned `2` after 52 tokens, with `finish_reason=stop`. |

The Inkling warm-up showed that an eight-token cap could terminate before a visible answer. The protocol now uses a 128-token cap for all arms, records reasoning and final channels separately, and still scores only a complete final A–J answer. This avoids counting an answer embedded in reasoning as correct. The longer cap does not guarantee every model will answer within the limit; truncations remain invalid and in the denominator. A final options check against the exact runner flags passed; the `/props` endpoint returned the GGUF chat template, with Inkling template SHA-256 `a04653367fbabaf38e91c426b8572ec18b1342dee6675caa8ce9564b6877da94` and one server slot.

The first Inkling API attempt used malformed shell-quoted JSON and received HTTP 400. The loader remained healthy; a corrected request sent with Python's JSON encoder returned HTTP 200. No output from the malformed request was used as model evidence.

## Passive system state

Before the preflight, host load was 0.30/0.32/0.21 and 90 GiB was available. The existing user llama-server showed 0.1% CPU. At 00:49:57 UTC after the preflight, GPU0 remained at 14,855 MiB and 0% utilization; GPU1 remained at 0 MiB and 0%. The user server was still PID 1164. The temporary CPU servers exited after each check.

## Evidence and next execution state

- [Pinned protocol](../research/2026-12-07-mmlu-pro-cpu-comparison-protocol.md) and [machine-readable protocol](evidence/2026-12-07-p0-19b-cpu-protocol.json).
- Per-model server load logs: [Inkling](evidence/2026-12-08-p0-19b-preflight/inkling-load.txt), [Qwen4 base](evidence/2026-12-08-p0-19b-preflight/qwen-base-load.txt), and [Qwen4 with adapter](evidence/2026-12-08-p0-19b-preflight/qwen-adapter-load.txt).
- Exact runner option and chat-template metadata check: [runner flags and `/props`](evidence/2026-12-08-p0-19b-preflight/runner-flags-props.txt).
- The reproducible CPU runner and standard-library scoring tests are [run_mmlu_pro_cpu_pilot.py](../../scripts/run_mmlu_pro_cpu_pilot.py) and [test_mmlu_pro_cpu_pilot.py](../../scripts/test_mmlu_pro_cpu_pilot.py).

No scored quality responses have been collected. P0.19b.2 remains in progress until all 100 items finish once for each of the three arms and the raw outputs and paired analysis are validated. P0.7/P0.10 still gate expanded GPU comparisons.
