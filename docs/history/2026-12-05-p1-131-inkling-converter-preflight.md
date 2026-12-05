# P1.131 Inkling converter-input preflight

- **Date:** 2026-12-05
- **Change:** added an offline validator that joins the exact IQ3_S source inventory and 704-record source-role map with both pinned GGUF metadata checks, the non-executable tokenizer contract, rendered template evidence, and both-artifact EOS/EOT validation.
- **Checks:** source/role map names and all tensor metadata match; all roles remain `runtime_supported=false`; only known reader type IDs are present; source model/revisions/hashes match; both model variants appear in metadata and stop-token evidence; template/tokenizer hashes agree; missing/incorrect evidence fails closed.
- **Result:** 704 records preflight successfully. Output includes SHA256 for each input evidence file, lists runtime families still absent, and unconditionally sets `conversion_allowed=false` and `runtime_executable=false`.
- **Validation:** `python3 scripts/test_validate_inkling_converter_inputs.py` — 5 passed. CLI generation passed. `py_compile` and `make docs-check` passed.
- **Evidence:** [machine-readable preflight](evidence/2026-12-05-p1-131-converter-input-preflight.json), [validator](../../scripts/validate_inkling_converter_inputs.py), [tests](../../scripts/test_validate_inkling_converter_inputs.py), [P1.122 role map](evidence/2026-12-05-p1-122-inkling-tensor-role-map.json), [P1.128 input contract](evidence/2026-12-05-p1-128-inkling-model-input-contract.json), [P1.129 template output](evidence/2026-12-05-p1-129-chat-template-render.json), [P1.130 stop-token record](evidence/2026-12-05-p1-130-stop-token-validation.json).
- **Limitations:** this is a conversion-input gate, not a converter. No weights were decoded or rewritten. `llm.asm` still has no Inkling loop graph, recurrent state, quantized-weight runtime, or adapter path. No GPU was used.

## Next

P1.132 — specify a versioned Inkling-only container extension that preserves GGML type/layout and source tensor identity without converting weights or changing the Qwen3 `.asmbin` format.
