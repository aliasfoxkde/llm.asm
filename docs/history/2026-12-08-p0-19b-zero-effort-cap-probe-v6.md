# P0.19b — Protocol v6 adapter cap probe failed

**Date:** 2026-12-08 UTC.  
**Disposition:** no scored items; do not start the full pilot under v6.

The pinned Qwen4 IQ3_XXS + Pi-Agent v2 arm loaded on CPU with CUDA hidden, six server threads pinned to CPUs 0–5, adapter scale 1.0, context 8192 and a 4096-token completion cap. The all-arm v6 warm-up had passed, but question 8533 did not satisfy the cap gate: it finished with `finish_reason=length`, 4096 completion tokens, 229 prompt tokens, 8742 final-content characters, no reasoning-channel text, `valid=false`, and 2426.149 seconds request latency. The final content began with a worked solution to the differential-equation question and continued beyond the cap. The model ignored the instruction to return one letter even with its native `reasoning_effort=off` value.

The server used 598.33% of one core (99.72% of the six pinned cores) during the scored request and peaked at 34,400,392 KiB RSS. The telemetry sampler observed up to 80°C on the X5675 core sensors (reported high 80°C, critical 96°C). GPU0 stayed at 0% with 14,855 MiB belonging to the existing hosted service; GPU1 stayed at 0% and 0 MiB. No GPU workload was started.

This is a protocol/output-format failure, not a model quality score. Protocol v7 uses the pinned server's documented GBNF grammar support to constrain each response to exactly one of that question's available option letters for every arm, including warm-ups. Output grammar, parser behavior, and all-arm preflight must pass deterministic tests and a fresh adapter cap probe before scoring. This changes the evaluation from free-form answer formatting to constrained multiple-choice selection; that limitation will be explicit in result reporting.

Evidence: [probe manifest](evidence/2026-12-08-p0-19b-zero-effort-cap-probe-v6/probe_manifest.json), [raw response and metadata](evidence/2026-12-08-p0-19b-zero-effort-cap-probe-v6/qwen4_iq3_xxs_pi_agent_v2/), [server log](evidence/2026-12-08-p0-19b-zero-effort-cap-probe-v6/qwen4_iq3_xxs_pi_agent_v2/server.log), [runner log](evidence/2026-12-08-p0-19b-zero-effort-cap-probe-v6/runner.log), and [CPU/GPU telemetry](evidence/2026-12-08-p0-19b-zero-effort-cap-probe-v6/telemetry.log). Runner SHA-256: `efd5e90a0aedc9d6bb9faf60c920dddd13012014bf5e2a9f72d2b43cab70ed27`.
