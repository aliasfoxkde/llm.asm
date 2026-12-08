# P0.19b v7 adapter cap probe

**Date:** 2026-12-08 UTC.
**Disposition:** cap/output-format gate passed; answer was incorrect and is not a quality result.

The pinned v7 CPU-only runner loaded Qwen4 IQ3_XXS with Pi-Agent v2 at scale 1.0 on T5500 CPUs 0–5, with CUDA hidden. Adapter-arm question 8533 used the per-item grammar `root ::= [A-J]` and returned one available option letter. The response was valid and ended with `finish_reason=stop` after 94.153 seconds (229 prompt tokens, 2 completion tokens). The selected choice was incorrect. The gate checks output validity and termination only; its pass does not indicate model correctness.

During the scored request, the server used 561.59 CPU seconds across 94.15 wall seconds: 596.47% of one logical core, or 99.41% of six pinned cores. Peak RSS was 19,957,196 KiB. Model load took 4.054 s. A continuous thermal sampler was not active for this cap probe; the post-run sensor snapshot is in `host-state.txt` and is not presented as the run peak. GPU0 remained at 0% with 14,855 MiB allocated to the user's service; GPU1 remained at 0%/0 MiB. No GPU workload was started.

This clears the runtime preflight and cap-probe gates for the constrained 100-item CPU pilot. Scoring still requires all three arms to complete and validate. The pilot remains limited to constrained multiple-choice quality and CPU performance; it is not free-form instruction following, broad intelligence, long-context or full-runtime evidence.

**Evidence:** [raw cap-probe bundle](evidence/2026-12-08-p0-19b-constrained-cap-probe-v7/). Probe manifest SHA-256: `74531ab85e2c2fbf6933238c18c9f236762bddf6d5b050d57db9c6786149cc22`. Runner SHA-256: `338f77a5ddd7798487df87bf5438c324ff998da34106b552ebe0a917ed7d4f4d`.
