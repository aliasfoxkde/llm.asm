# P1.144 Inkling GGUF tensor-view catalog

- **Date:** 2026-12-05
- **Result:** added an isolated read-only catalog that turns a pinned Inkling sidecar into typed tensor descriptors, cross-checked against the exact 704-record IQ3_S inventory and source-role map.
- **Behavior:** exposes source name, shape/rank, raw GGML numeric type/name, absolute and relative offsets, payload byte length, alignment, and source role. Unknown types remain numeric source IDs; this code does not open payloads, decode, convert, or execute them.
- **Validation:** six deterministic tests pass on the committed IQ3_S inventory and sidecar, including duplicate name, type/range drift, executable flag and missing name rejection. CLI catalog generation passes with 704 records; Python compilation and [docs checks](evidence/2026-12-05-p1-144-docs-check.txt) pass.
- **Evidence:** [machine-readable catalog](evidence/2026-12-05-p1-144-tensor-view-catalog.json), [test log](evidence/2026-12-05-p1-144-tensor-view-tests.txt), [catalog module](../../scripts/inkling_tensor_views.py), [tests](../../scripts/test_inkling_tensor_views.py).
- **Limitations:** no source weight payload was opened; the API is metadata-only. The Qwen3 loader/converter and Inkling inference remain unchanged and Inkling remains unsupported.
- **Next:** P1.145 — implement bounded raw payload reads through validated tensor views, requiring an exact source file identity and rejecting truncation/range drift; retain raw GGML bytes with no decoding or model execution.
