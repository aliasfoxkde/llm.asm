# P1.133 Independent Inkling sidecar validation

- **Date:** 2026-12-05
- **Scope:** independently read the serialized P1.132 sidecar and compare it with the pinned model manifest, IQ3_S inventory, and metadata validation record. The validator does not import or call the sidecar builder.
- **Result:** validated all 704 source tensor records, raw GGML IDs/names, shapes, byte ranges, alignment, source and architecture identities. The machine result hashes the serialized sidecar and source inventory; it fixes executable and transformed claims to false.
- **Adversarial checks:** reject unknown sidecar versions, GGML ID tampering, duplicate or changed tensor identity, pinned source hash drift, model revision drift, and executable claims.
- **Validation:** `python3 scripts/test_validate_inkling_sidecar.py` — 5 passed. CLI serialized-artifact validation passed; Python compilation and `git diff --check` passed.
- **Limits:** this proves the metadata artifact matches existing pinned inventory evidence. It does not recompute the source GGUF file hash from model bytes, read weights, perform inference, or enable conversion.
- **Next:** P1.134 — reconcile the pinned Pi LoRA adapter manifest and 192-record tensor inventory against upstream adapter configuration and base-model identity; metadata-only.
