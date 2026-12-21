# Model manifest v1

**Status:** proposed contract (P1-01/P1-02/P1-03). This schema records the immutable identity of one model artifact: source revision, artifact hash, quantization type, tokenizer and chat-template hashes/versions, optional tensor descriptors, and capture provenance. It is a planning artifact: no `llm.asm` runtime consumes it yet, and a valid manifest does not imply model loadability, quality, or runtime support.

The [JSON Schema](model-manifest-v1.schema.json) is Draft 2020-12. Unknown facts are not representable: every required field must carry a real value, and `artifact_sha256` has no null form because an unhashed artifact has no manifest identity.

## Field rules

- `model.revision` and `provenance.source_revision` are lowercase hex, 7–64 characters.
- `model.artifact_sha256`, `tokenizer.tokenizer_sha256`, `tokenizer.template_sha256` and `chat_template.template_sha256` are lowercase SHA-256 hex digests.
- `quantization.type` and `tensors[].type` are restricted to the 15 names in the pinned GGML type registry (`scripts/gguf_raw_metadata_inventory.py` `GGML_TYPES`); unknown types fail closed.
- `tensors[].block` is the element count per quantization block and must equal the registry value for the declared type; `tensors[].offset` must be a multiple of `tensors[].alignment`. These two are semantic checks the schema cannot express and are enforced by `scripts/test_model_manifest_schema.py`.
- `tokenizer.template_version` and `chat_template.template_id` are identity strings: changing either invalidates prompt-segment and KV caches that were keyed on the old identity.

## Fixtures

Valid and invalid examples live in [fixtures/](fixtures/): `model-manifest-valid.json` passes the schema and the semantic checks; `model-manifest-invalid-*.json` are rejected (missing hash, unknown quant type, negative shape dimension, misaligned offset). Checked by `scripts/test_model_manifest_schema.py`.
