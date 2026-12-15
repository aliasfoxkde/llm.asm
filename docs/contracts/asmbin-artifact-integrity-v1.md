# .asmbin artifact integrity v1

**Status:** stable runtime/storage contract for model artifacts. Defines what the inference runtime guarantees about a mapped `.asmbin` and what the surrounding tooling must enforce.

## 1. Runtime guarantee: structural validation only

`model_init` ([shared/transformer.asm](../../shared/transformer.asm)) performs **structural** validation before any tensor is dereferenced:

- magic `ASML` and version ∈ {1, 2, 3};
- every header field and section range checked against the file size by `validate_asmbin` (dimension bounds, power-of-two hash mask, section offsets/lengths within the file, v3 descriptor-table consistency);
- the file is mapped `MAP_PRIVATE` + `PROT_READ` ([shared/syscalls.asm](../../shared/syscalls.asm) `sys_mmap_file`).

The runtime does **not** compute or verify a content digest of the mapped bytes. It trusts that the artifact is immutable for the lifetime of the mapping. A structurally valid file whose weight bytes are altered in place is **not** rejected by the runtime; it produces silently wrong output.

## 2. Mapped-view lifetime

`MAP_PRIVATE` + `PROT_READ` maps the page-cache pages read-only into the process. Reads observe the page cache, so a concurrent in-place mutation of the backing file (e.g. `write()` over the same inode) **is** visible to an established mapping. The mapping is therefore only stable while the artifact is immutable. The runtime never re-validates after `model_init` returns.

Consequence: an artifact must not be mutated between `model_init` and process exit. This is an operating-system/storage precondition, not something the runtime re-checks.

## 3. Immutable-storage contract (enforced by tooling)

Because the runtime does not verify content, immutability is enforced one layer up, where a digest is available:

- **Test harness:** every model-backed verification script pins `MODEL_SHA256` and rejects a mismatch before inference (e.g. [scripts/verify_inkling_token_embedding.py](../../scripts/verify_inkling_token_embedding.py): `sha256(model) != MODEL_SHA256`).
- **Config runner:** [scripts/runtime_config_runner.py](../../scripts/runtime_config_runner.py) computes `file_sha256(model_path)` and requires `verified_model_sha256 == model_sha` from the recommendation before launch (`model_file_sha256_mismatch`).
- **Fingerprint:** [model-fingerprint-v1](../formats/model-fingerprint-v1.md) records each artifact's `sha256`; replacing an artifact invalidates the model key.

The contract is: **a `.asmbin` consumed by the runtime must be content-immutable, and its SHA-256 must match the digest recorded by the consuming tooling.** The runtime's structural validation is a necessary but not sufficient guard; the digest check is the integrity guard.

## 4. Detection and rejection

- Structural corruption (bad magic/version, out-of-range fields, truncated sections, inconsistent v3 descriptor table) is rejected at load with exit code 2 and `invalid .asmbin` on stderr. Covered by [scripts/test_asmbin_export_metadata.py](../../scripts/test_asmbin_export_metadata.py) malformed cases.
- Content mutation (altered weight bytes) changes the file's SHA-256 and is therefore rejected by the digest-pinning tooling above. It is **not** rejected by the runtime alone. [scripts/test_asmbin_artifact_integrity.py](../../scripts/test_asmbin_artifact_integrity.py) proves the digest detects in-place mutation and that the runtime accepts a structurally valid but content-mutated file (documenting the limitation).

## 5. Accepted limitation

The runtime does not revalidate content after mapping and does not embed a content digest in the `.asmbin` header. Adding a header digest would require a format version bump and a runtime hashing pass over the full artifact (cost on the load path). The chosen contract keeps the load path cheap and places integrity enforcement where digests already exist (test harness, config runner, fingerprint). Consumers that cannot guarantee artifact immutability must verify the SHA-256 before launch.
