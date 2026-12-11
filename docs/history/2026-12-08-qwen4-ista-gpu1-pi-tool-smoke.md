# P0.19f.2 — Official ISTA Qwen4 + Pi-Agent tool-call smoke on GPU1

**Captured:** 2026-12-08 UTC  
**Host:** Dell Precision T5500 at `192.168.0.203`  
**Result:** exact ISTA IQ3_XXS model and Pi-Agent v2 adapter completed one required function-call request on UUID-pinned V100 GPU1 using upstream llama.cpp.

## Setup and result

The run used the immutable P0.19f model/adapter files, the shared BF16 n-gram shard, and upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948` (binary SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`). The server loaded the adapter with `--lora`, exposed only GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`, requested all layers on that device (`-ngl all -sm none`), and held the shared GPU lock. Context was 1,024, with batch 128, ubatch 64, one CPU thread and one slot.

A deterministic OpenAI-compatible request set `tool_choice=required` for an `add` function, temperature 0 and seed 42. The response had `finish_reason=tool_calls`, function name `add`, and arguments `{"a":1,"b":1}`. It processed 200 prompt tokens and generated 54 completion tokens. The function was not executed.

| Metric | Observed |
|---|---:|
| Prompt processing | 109.10 tokens/s |
| Decode | 35.77 tokens/s |
| Server request time | 3.315 s |
| GPU memory peak (12 one-second samples) | 14,041 MiB |
| GPU utilization peak | 81% |
| GPU temperature peak | 52 °C |
| GPU power peak | 99.44 W |

After shutdown GPU1 returned to 0 MiB / 0%; at the final sample it was 50 °C and 58.25 W. GPU0 remained hidden from the process and retained its existing 14,855 MiB allocation / 0% utilization. The active six-core CPU pilot overlapped this brief run; therefore the token rates are descriptive only, not an isolated performance baseline.

Raw response, server log and one-second GPU telemetry are in [evidence](evidence/2026-12-08-qwen4-ista-gpu1-pi-tool-smoke/). This validates upstream runtime loading and one tool-call generation on GPU1. It does not show tool execution, broader Pi-Agent quality, production throughput, full-context behavior, or an `llm.asm` model/adapter path. The P0.7 physical-power gate remains open for sustained and multi-GPU testing.
