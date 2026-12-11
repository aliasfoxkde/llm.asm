# P0.19b v7 all-arm constrained-output preflight

**Date:** 2026-12-08 UTC.
**Disposition:** passed warm-up gate; no scored items and no GPU workload.

The pinned v7 runner loaded each arm on the T5500 with CUDA hidden and six server threads pinned to CPUs 0–5. Each response used the per-item GBNF grammar `root ::= [A-D]`, returned one available option letter, finished with `stop`, and emitted no reasoning-channel characters. Warm-up latencies were 32.334 s for Qwen4 IQ3_XXS base, 32.512 s for Qwen4 IQ3_XXS + Pi-Agent v2 at scale 1.0, and 51.976 s for Inkling IQ3_S. These are preflight timings, not pilot performance results.

The evidence manifest reports `status=passed`, pins llama.cpp source `72a780e6a6b5e64aee96379f67765760003d7948`, and records runner, dataset, server, and model/adapter hashes. Passive telemetry sampled CPU core temperatures through 61°C (sensor high 80°C; critical 96°C). Across 39 GPU samples per card, GPU0 remained 0% with 14,855 MiB allocated by the user's service; GPU1 remained 0% with 0 MiB allocated. No GPU0 process was changed and no GPU workload ran.

This gate proves the runner can load all arms and return grammar-constrained output. It is not a correctness score, free-form instruction-following result, full pilot, or `llm.asm` inference result. The adapter question-8533 cap probe remains required before the 100-item CPU pilot.

**Evidence:** [raw preflight bundle](evidence/2026-12-08-p0-19b-constrained-output-preflight-v7/), including `preflight_manifest.json`, per-arm warm-ups, server logs/properties, runner log, and telemetry. Manifest SHA-256: `3706e0e6678ccbf4e57f28f8b4c2763786a63bc8ba1d8c568620dcc3c4ae0a05`.
