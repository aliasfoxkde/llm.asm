# P2.13c — UUID-pinned Volta longer-prefill smoke

**Date:** 2026-12-08 UTC  
**Status:** bounded 1,024-token prefill and one-token decode completed; no quality or throughput claim.

The T5500 `gpu-volta` binary processed 1,024 copies of token ID `14324`, with `-c 2048`, `-n 1`, greedy decoding, one host thread and `CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d`. It generated token `38297`. The token stream is synthetic, not natural language, and there is no CPU-logit comparison for this run. This checks that the UUID-pinned route can prefill beyond the short-prompt cases without failing; it does not establish long-context quality.

Observed prefill was 1.98236 seconds (`516.55 tok/s`) and one-token decode timing was discarded. The CPU pilot remained active on SMT sibling cores, so prefill timing is not a baseline. After ten seconds of cooldown, GPU1 returned to 0 MiB / 0%, 43°C and 25.92 W under its unchanged 150 W configured limit. GPU0 remained at 14,855 MiB / 0%.

Exact model, binary, input, device and telemetry metadata: [evidence directory](evidence/2026-12-08-p2-13c-volta-long-prefill/). P2.13 remains partial; repeated quality, representative long-context prompts, CPU parity and reliability coverage remain open.
