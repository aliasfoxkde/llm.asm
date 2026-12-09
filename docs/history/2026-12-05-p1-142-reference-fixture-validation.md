# P1.142 Inkling upstream reference fixture validation

- **Date:** 2026-12-05
- **Result:** the saved CPU-only llama.cpp base and Pi-LoRA reference fixtures match the pinned project model/adapter artifacts and tokenizer prompt IDs. Both TSVs have their pinned SHA256, eight exact prompt IDs, three positions, 16 ranked logits per position and matching greedy tokens.
- **Validator:** [reference fixture verifier](../../scripts/reference/verify_inkling_logits_fixture.py); it reads only manifests and saved TSV output.
- **Validation:** five deterministic mutation tests pass; CLI validation of the saved fixture passes. See [test log](evidence/2026-12-05-p1-142-fixture-tests.txt) and [documentation check](evidence/2026-12-05-p1-141-142-docs-check.txt).
- **Evidence:** [machine-readable validation](evidence/2026-12-05-p1-142-reference-fixture-validation.json), [original fixture manifest](evidence/2026-12-04-t5500-inkling-logits-fixtures.json), [base top-k TSV](evidence/2026-12-04-t5500-inkling-base-topk.tsv), [adapter top-k TSV](evidence/2026-12-04-t5500-inkling-pi-adapter-topk.tsv).
- **Limitations:** these are upstream llama.cpp reference outputs, not `llm.asm` results or semantic quality evidence. The adapter run uses the quantized IQ3_S base. No GPU execution occurred.
- **Next:** P1.143 — add a deterministic CPU-only output comparator for `llm.asm` versus the validated upstream fixture format, with explicit model/runtime identity and tolerance inputs; do not wire it into an unsupported Inkling runtime.
