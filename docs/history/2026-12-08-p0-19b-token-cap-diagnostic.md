# P0.19b completion-cap diagnostic

**Date:** 2026-12-08 UTC  
**Disposition:** diagnostic only; excluded from all model comparisons.

## Observation

The first CPU quality-pilot launch used the pinned 128-token cap and stopped after 25 questions in the Qwen4 + Pi-Agent v2 arm. Twelve responses reached `finish_reason=length` at exactly 128 completion tokens and returned an empty final-answer field. Thirteen responses stopped normally; 12 were correct under the strict parser. The valid subset is not a comparable quality result because the cap invalidated nearly half the responses.

The run used the pinned b12974 upstream server, the six-core CPU-only configuration, and the exact recorded model/dataset artifacts. At observation, the test server used about 592% CPU across six pinned cores. The periodic monitor recorded GPU1 at 0%/0 MiB; GPU0 remained the user's separate server at about 14,855 MiB. Maximum observed CPU core temperature in the captured interval was 76 C (80 C high threshold). The test server and parent runner were stopped after preserving all 25 flushed response records; the user's PID 1164 server was not changed.

## Corrective action

The protocol and runner now default to a configurable 512-token cap. The cap is included in the run manifest, and resume rejects a changed cap. The corrected run must use a fresh output directory; this partial 128-token run remains preserved and is not resumable into the corrected dataset. No result from this attempt is used to compare models.

## Evidence

- [Partial raw responses and server artifacts](evidence/2026-12-08-p0-19b-128-token-diagnostic/adapter-arm/)
- [Original run manifest](evidence/2026-12-08-p0-19b-128-token-diagnostic/run_manifest.json)
- [Periodic CPU/GPU/thermal telemetry](evidence/2026-12-08-p0-19b-128-token-diagnostic/telemetry-periodic.txt)
- [Thread/affinity samples](evidence/2026-12-08-p0-19b-128-token-diagnostic/threads-periodic.txt)

The runner progress log was transient and is not present in the retained evidence tree. The raw `responses.jsonl` SHA-256 is `7097bb2d2e5c306b2efcca6ca2f326656a229c2909a5b8102ed4df4758fa50e7`. It contains 25 unique items from the pinned 100-question set; 12 ended at the cap with `length`, 13 ended with `stop`, and all 12 capped records have no final text. This is protocol validation evidence, not an accuracy claim.
