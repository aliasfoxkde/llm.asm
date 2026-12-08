# P0.19b 512-token completion-cap diagnostic

**Date:** 2026-12-08 UTC  
**Disposition:** diagnostic only; excluded from model comparisons.

## Observation

The corrected CPU pilot used a 512-token completion cap. After nine questions in the Qwen4 + Pi-Agent v2 arm, one response (question ID `1657`) exhausted all 512 completion tokens with `finish_reason=length` and no final-channel text. Its raw reasoning channel was 2,057 characters. Eight responses ended normally; eight parsed as valid, seven matched the gold answer. This is not a model-quality estimate: cap exhaustion makes the valid-answer rate partly a function of the output limit.

The run used the pinned b12974 upstream server, dataset and artifacts, CPU-only settings, six threads pinned to CPUs 0–5. The server reached about 594% CPU; maximum temperature in the captured telemetry was 76 C (sensor high threshold 80 C). GPU1 remained at 0%/0 MiB and GPU0 remained the user's server at 14,855 MiB. The runner and its test server were stopped after preserving the nine flushed response records; the user's server PID 1164 was left untouched.

## Corrective action

The common completion cap is now 2048, below the 4096 context limit and with room for both reasoning and a final answer on the pinned prompts. The cap is manifest-pinned, and resume rejects any settings mismatch. Both 128- and 512-token attempts are diagnostic only; the scored comparison must use a fresh output directory.

## Evidence

- [Partial raw responses, server properties, warm-up and server log](evidence/2026-12-08-p0-19b-512-token-diagnostic/adapter-arm/)
- [Original 512-token run manifest](evidence/2026-12-08-p0-19b-512-token-diagnostic/run_manifest.json)
- [Machine-readable diagnostic outcome](evidence/2026-12-08-p0-19b-512-token-diagnostic/diagnostic_outcome.json)
- [Periodic CPU/thermal/GPU telemetry](evidence/2026-12-08-p0-19b-512-token-diagnostic/telemetry-periodic.txt)

The runner output log was transient and is not present in the retained evidence tree. The raw response file SHA-256 is `656d57eb2a527a181b041336f2d6769e8ea897bce53ab7e317d1ab826d70af73`. It contains nine unique items: eight `stop`, one `length`; the capped row has no final answer and is excluded from every model comparison.
