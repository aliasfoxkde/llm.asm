# P1.200 — Model-backed convolution visits across core passes

- **Date:** 2026-12-05
- **Result:** complete; captured the same physical-layer convolution at each of the three loop-core passes.
- **Capture:** pinned upstream llama.cpp CPU callback selected occurrence 0/1/2 of `blk.6.attn_post_conv.weight` for pass 0/1/2. Each capture used the fixed eight-token prompt, CPU-only execution, one thread and zero GPU layers.
- **Visit mapping:** layer 6 pass 0 → slot 6; pass 1 → slot 24; pass 2 → slot 36. The planner-derived `attn_post` channel interval is `[2048,4352)` for each visit.
- **Validation:** all three upstream F32 filters match hash-verified GGUF ranges. The role/visit-bound C operator matches source output equations within the recorded `1e-5` tolerance; each trace also passes tail, outside-slice, nonselected-slot, bulk/two-chunk, and reset/replay checks.
- **Tests:** static verifier tests, scalar C/no-AVX suite, `make docs-check`, and `git diff --check` pass.
- **Evidence:** [pass validations](evidence/2026-12-05-p1-200-pass-validation.txt), [pass 0 capture](evidence/2026-12-05-p1-200-layer6-pass0.tsv.gz), [pass 1 capture](evidence/2026-12-05-p1-200-layer6-pass1.tsv.gz), [pass 2 capture](evidence/2026-12-05-p1-200-layer6-pass2.tsv.gz), [capture logs](evidence/2026-12-05-p1-200-pass0-capture.txt), [build log](evidence/2026-12-05-p1-200-capture-build.txt), [verifier tests](evidence/2026-12-05-p1-200-verifier-tests.txt), [C tests](evidence/2026-12-05-p1-200-conv-tests.txt), [documentation checks](evidence/2026-12-05-p1-200-docs-check.txt), and each pass's validation JSON.
- **Boundary:** one static convolution at one core layer; other core-layer operators, full graph execution, generation, adapters, quality and performance remain unvalidated.
- **Next:** P1.201, capture dynamic K/V convolutions across the three passes of a full-attention core layer (complete).
