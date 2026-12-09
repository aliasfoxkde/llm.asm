# P0.19b.2 — Final matched CPU pilot results

**Completed:** 2026-12-08 17:55 UTC  
**Host:** Dell Precision T5500 at `192.168.0.203`  
**Result:** all three pinned CPU-only arms completed the 100-item v7 pilot. The independent integrity auditor passed all 300 rows; the pinned runner produced the per-arm scores and paired analysis.

## Protocol and controls

This is the pinned 100-item local MMLU-Pro subset and constrained-choice v7 protocol, not the official leaderboard evaluation. Each arm used the same item order, prompt, per-item grammar restricted to that question's available answer letters, and deterministic decoding settings. The exact dataset, model/adapter artifacts, source, upstream engine binary, runner and output hashes are in the [run manifest, summary and audit evidence](evidence/2026-12-08-p0-19b-cpu-pilot-v7-final/).

The reference engine was upstream llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948` (`b12974`), server SHA-256 `d36a431a030b9828bd9208f102f5dda367e10f58709693f9f418d0f023a46eba`. The T5500 has six physical Xeon X5675 cores and twelve logical CPUs. Each arm used six threads pinned to CPUs 0–5, zero GPU layers, CUDA hidden, context 8,192, batch 512, ubatch 128, F16 KV and one slot. The three scored server processes each averaged approximately 99% utilization of the six pinned cores.

The complete run took about 10 hours 38 minutes. Peak RSS was 47.5 GiB for Qwen4 base, 47.7 GiB for Qwen4 + Pi-Agent v2, and 19.7 GiB for Inkling. The CPU telemetry sampled a maximum core temperature of 80°C, equal to the sensor's configured high threshold; no sample exceeded it. At completion, sampled core temperatures were 44–51°C. The pilot had no GPU visibility. At the post-run inventory GPU1 was idle at 0 MiB / 0%; GPU0 remained allocated to the existing hosted service at 14,855 MiB / 0%. No swap was used.

## Results

| Arm | Correct / 100 | Accuracy (Wilson 95% CI) | Median / p95 response latency | Aggregate generated-token rate | Aggregate questions/s | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 GSQ-RCO IQ3_XXS base | 49 | 49% (39.4–58.7%) | 85.45 / 198.84 s | 3.78 tok/s | 0.01013 | 47.5 GiB |
| Qwen4 GSQ-RCO IQ3_XXS + Pi-Agent v2 | 49 | 49% (39.4–58.7%) | 88.07 / 203.99 s | 3.66 tok/s | 0.00983 | 47.7 GiB |
| Inkling 2 Mini IQ3_S base | 14 | 14% (8.5–22.1%) | 152.70 / 396.78 s | 2.12 tok/s | 0.00552 | 19.7 GiB |

All 300 outputs were valid available choices and normally stopped; there were zero invalid answers or request errors. The paired Qwen4-base minus Inkling accuracy difference was +35 percentage points (paired bootstrap 95% interval +24 to +46 points; exact McNemar two-sided `p=1.77e-7`, 41 base-only wins, six Inkling-only wins). Base and adapter accuracy were equal on this subset (five wins each, 90 ties; paired interval −6 to +6 points). These comparisons are for this fixed pilot and do not establish broad intelligence, coding, long-context or overall product superiority.

Within this protocol, Qwen4 base and Pi-Agent v2 tied on accuracy. The adapter arm was about 3% slower in aggregate generated-token rate and about 3% slower in median response latency than base; this small, single-run difference is descriptive, not a replicated adapter performance result. The correct answer rate is a local reference result, not a claim about official MMLU-Pro performance. The constrained format and 100-item sample limit generalization.

## Integrity and reproducibility

The completed manifest is `status=complete`. The independent committed read-only auditor passed every response against the pinned dataset, runner, server and artifact identities; each arm has 100/100 structurally valid records and the saved response SHA-256 matches the final audit. The auditor itself reports no score; `summary.json` is the score output from the pinned runner. Both files, all raw response JSONL, per-arm metadata, server logs, warm-ups, run manifest and host telemetry are archived in [final evidence](evidence/2026-12-08-p0-19b-cpu-pilot-v7-final/). The same auditor's fail-closed `--require-complete` mode exited successfully.

This measures upstream llama.cpp only. It does not exercise `llm.asm`, validate a Qwen4/Inkling assembly runtime, or measure GPU performance. The runtime is `b12974`; the adapter publisher recommends a later build, so the adapter result is specific to this pinned runtime. GPU comparisons remain gated by P0.7 physical/power evidence and P0.10 RTX availability.
