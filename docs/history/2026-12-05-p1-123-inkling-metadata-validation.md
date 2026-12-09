# P1.123 pinned Inkling metadata validation

- **Date:** 2026-12-05
- **Status:** complete for the captured header metadata in both pinned GGUF variants; validation result remains non-executable.
- **Result:** 24 architecture, loop, attention, MoE, context, vocabulary and output-cap fields match the pinned manifest for IQ3_S and IQ3_XXS. Both inventories contain 704 records and match pinned artifact size/revision. Tokenizer and chat-template source identity requires complete immutable revision, byte count and SHA256 pins.
- **Manifest correction:** validation rejected the chat-template SHA256 because it had an extra trailing character. A fresh immutable-revision fetch confirmed 6,868 bytes and SHA256 `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`; the manifest is corrected. The tokenizer fetch also confirmed its pinned size/hash. The downloaded files were not retained.
- **Verification:** `python3 scripts/test_inkling_model_metadata.py` — 5 tests passed. Both IQ3_S and IQ3_XXS CLI validation runs passed with 24 fields each; `make docs-check` passed.
- **Evidence:** [machine-readable two-variant validation](evidence/2026-12-05-p1-123-model-metadata-validation.json), [tokenizer/template hash check](evidence/2026-12-05-p1-123-tokenizer-template-hash-check.txt), [test output](evidence/2026-12-05-p1-123-metadata-tests.txt), [validator](../../scripts/check_inkling_model_metadata.py), [tests](../../scripts/test_inkling_model_metadata.py).
- **Limitations:** captured inventories contain 37 selected architecture fields; this does not validate omitted tokenizer GGUF metadata, actual template rendering, tokenizer execution, model payload inference, adapter quality, or `llm.asm` runtime support.

## Next

P1.124 loads the pinned tokenizer JSON, matches upstream fixture prompt IDs, and parses the pinned template syntax. P1.61 remains blocked by T5500 network reachability; P0.7/P0.10 remain closed.
