# P0.19b — Protocol v6 all-arm CPU preflight

**Date:** 2026-12-08 UTC.  
**Disposition:** all-arm warm-up preflight passed; no scored items and no GPU work.

The pinned v6 runner loaded each arm on the T5500 with CUDA hidden, six threads pinned to CPUs 0–5, context 8192, and the requested template-native zero-effort setting. All three warm-up calls ended with `finish_reason=stop` and nonempty final content. Qwen4 base (`off`) took 15.106 s; Qwen4 + Pi-Agent v2 (`off`, adapter scale 1.0) took 15.827 s; Inkling IQ3_S (`none`) took 62.220 s. The three final responses contained one character each. The Qwen4 arms emitted no reasoning channel; Inkling emitted 129 reasoning characters despite `none`, which is retained as an observed template/runtime behavior. This gate checks completion, not answer quality.

The remote manifest records artifact and runner hashes and server resource metadata. At the post-run snapshot, GPU0 was 0% utilized with 14,855 MiB allocated by the existing hosted service; GPU1 was 0% utilized with 0 MiB allocated. The user's GPU0 service was not modified. The preflight runner and its model servers had exited. The separate hosted llama-server remained alive on port 8180 at approximately 0.1% CPU.

This passes only the v6 warm-up gate. The adapter-arm question 8533 cap probe must return a valid final answer before the 100-item scored pilot. No MMLU-Pro score or `llm.asm` inference support is claimed.

Evidence: [preflight manifest](evidence/2026-12-08-p0-19b-zero-effort-preflight-v6/preflight_manifest.json), [host/GPU state](evidence/2026-12-08-p0-19b-zero-effort-preflight-v6/host-state.txt), and per-arm warm-ups, server properties, metadata and logs in the same directory. Manifest SHA-256: `76c5b2e5f09e67761573706667b2b2c02a081985d5c2033fb922122f07fb5df2`.
