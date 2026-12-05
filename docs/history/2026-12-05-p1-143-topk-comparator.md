# P1.143 Inkling reference top-k comparator

- **Date:** 2026-12-05
- **Result:** added a deterministic comparator for a future `llm.asm` top-k output record against the pinned CPU-only upstream base or adapter fixture.
- **Contract:** candidate input names the `llm.asm` engine, exact model file/hash, optional adapter file/hash/scale, exact prompt token IDs, three positions, 16 ranked token/logit pairs per position, and greedy token. Absolute and relative tolerances are required caller inputs.
- **Validation:** five deterministic tests pass, including exact base and adapter matches, tolerance failure, wrong model/adapter identity, and nonfinite/negative tolerance rejection. Comparisons of TSV-derived candidates passed with zero tolerance; Python compilation and [repository docs checks](evidence/2026-12-05-p1-143-docs-check.txt) pass.
- **Tool:** [comparator](../../scripts/reference/compare_inkling_topk.py), [tests](../../scripts/reference/test_compare_inkling_topk.py).
- **Boundary:** this utility did not load a model or run inference. No `llm.asm` Inkling output exists yet, and passing synthetic TSV-derived candidates is comparator validation only.
- **Next:** P1.144 — implement the first CPU Inkling runtime source slice under the P1.140 boundary: a read-only, fail-closed GGUF model descriptor and tensor-view API. Keep it separate from Qwen3, preserve raw GGML types, and do not enable inference until all graph/operator and end-to-end parity gates pass.
