# P1.346 — Make SSE2 the default BF16 projection path

The normal `inkling_bf16_project_range` entry point now uses the baseline x86-64 SSE2 kernel. The scalar NASM implementation remains callable through `inkling_bf16_project_range_scalar`, and the explicit SSE2 API remains available for direct comparisons. This target is x86-64, where SSE2 is part of the required baseline; no runtime feature probe is needed. The P1.344 and P1.345 benchmark harnesses explicitly call the scalar entry point when measuring scalar results.

The P1.346 validator confirms that the default API matches explicit SSE2 exactly on all 3,072 model-backed projection values; SSE2 matches its grouped C oracle exactly and upstream within `1.907349e-6`. The default path also reproduces all 3,072 clipped `Rcur-0` callback values within `1.430512e-6` (tolerance `5e-5`). Invalid contracts, bounded row ranges/guards, scalar parity, and tail widths 1–9 pass. The same shared library hash (`fbbedbea695fa242c718218ddec6b328d5637840a8a3cfb0ed817946615f4ed5`) passed on Ryzen 7 5700U and T5500 Xeon X5675; no VEX/AVX instructions were found.

This is an operator API integration, not integration into a complete model graph. Python remains harness/fixture/evidence tooling; execution remains NASM. No GPU work was required. T5500 GPU0 remained at 14,855 MiB/0% and GPU1 at 0 MiB/0% in the post-validation observation.

Evidence: [local validation](evidence/2026-12-07-p1-346-validation.json), [T5500 validation](evidence/2026-12-07-p1-346-validation-t5500.json), [P1.345 benchmark evidence](2026-12-07-p1-345-bf16-sse2-benchmark.md).
