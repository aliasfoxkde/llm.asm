# Model fingerprint v1

**Status:** stable identity and runtime-contract schema for tuning-cache keys. A valid fingerprint proves only that the recorded inputs are internally consistent; it does not prove model loadability, quality, or `llm.asm` runtime support.

The [JSON Schema](model-fingerprint-v1.schema.json) records pinned model artifacts, architecture metadata, quantization and tensor inventory when known, adapters, lookup tables, tokenizer/template assets, and the context/KV/batch contract. Unknown facts are represented as `null`, never inferred. Examples are [Qwen4 ISTA IQ3_XXS](../history/evidence/2026-12-08-p4-2-model-fingerprint-qwen4.json) and [Inkling IQ3_S](../history/evidence/2026-12-08-p4-2-model-fingerprint-inkling.json).

## Fingerprint rules

Serialize `model` as UTF-8 JSON with sorted object keys, compact separators, and non-ASCII characters unescaped. `fingerprints.model_sha256` is SHA-256 of those bytes. This identity includes every supplied artifact digest and metadata field, including adapter/table/tokenizer/template. Replacing an artifact or changing its quantization/inventory therefore invalidates the model key. File names and repository revisions are included for provenance; a missing artifact hash remains `null` and does not masquerade as verified content.

Serialize `{"model_sha256": <digest>, "runtime_contract": <runtime_contract>}` by the same canonical procedure. `runtime_contract_sha256` is deliberately separate: changing context length, KV types, batch or microbatch invalidates compatible tuning without claiming that the underlying weights changed. Hardware and execution-environment IDs are separate and must be combined by profile consumers.

Shard and auxiliary artifacts are distinct entries in `weights`; for example, Qwen4's BF16 n-gram payload is not treated as an ordinary second IQ3_XXS shard. Tensor-type histograms use source-native identifiers and are `null` if the capture did not provide them. `lookup_table: null` means no independently hashed table was supplied in the captured configuration; it is not evidence that the engine has no internal tables.

Golden manifests preserve source provenance and support status. Qwen4 results currently represented here are upstream `llama.cpp` evidence, not `llm.asm` model-runtime validation. Runtime context is null where the source benchmark did not pin it. Refresh the actual runtime contract before calibration.
