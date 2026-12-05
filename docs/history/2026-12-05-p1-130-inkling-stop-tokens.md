# P1.130 Inkling EOS/EOT and message-end token validation

- **Date:** 2026-12-05
- **Artifacts:** pinned IQ3_S and IQ3_XXS GGUFs at revision `f0da1097633dd7c2f5733e4077cff861be122245`. The verifier fetched only each exact 11,977,856-byte header range, SHA-256 checked it, and read no tensor payload. It selected only the two relevant token rows from each GGUF `tokens` and `token_type` array.
- **Results for both artifacts:** metadata `tokenizer.ggml.eos_token_id=200006` and `tokenizer.ggml.eot_token_id=200006`; the pinned tokenizer maps 200006 to `<|content_model_end_sampling|>`. The pinned template's `<|end_message|>` maps to 200010. Both GGUF headers map these IDs to the same token strings, both have raw token type ID 3, and the IDs are distinct.
- **Pinned upstream stop semantics:** llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44` constructs an EOG set from configured end markers and inserts configured EOS/EOT into that set if absent, logging the warning seen in the T5500 run. `llama_vocab::is_eog` checks membership in this set. The warning therefore reflects the fallback path; it does not mean EOS is ignored. Do not treat `<|end_message|>` as EOS just because the template uses it to close a message.
- **Validation:** `python3 scripts/test_gguf_raw_metadata_inventory.py` — 4 passed; `python3 scripts/test_verify_inkling_stop_tokens.py` — 3 passed; exact-range live verification passed on both artifacts; bytecode compilation and `make docs-check` passed.
- **Evidence:** [both-artifact machine-readable result](evidence/2026-12-05-p1-130-stop-token-validation.json), [verifier](../../scripts/verify_inkling_stop_tokens.py), [range-fetch tests](../../scripts/test_verify_inkling_stop_tokens.py), [selected-array reader](../../scripts/gguf_raw_metadata_inventory.py), [reader tests](../../scripts/test_gguf_raw_metadata_inventory.py), [pinned upstream EOG construction](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-vocab.cpp#L3044-L3129), [pinned `is_eog`](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-vocab.cpp#L3339-L3341).
- **Limitations:** this proves metadata/token identity and pinned source fallback only. No inference was run to observe a generated EOS, no adapter behavior or semantic quality was tested, and no GPU was used.

## Next

P1.131 — build an offline, converter-only Inkling model-input validator that consumes the pinned GGUF metadata and role map and rejects unsupported tensor/runtime families before any weight conversion.
