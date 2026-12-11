# P5.8 — Profile bundle export and import

Implemented a versioned JSON bundle for measured runtime profile recommendations. Export preserves raw calibration JSON bytes and per-capture SHA-256, the combined calibration digest, hardware/model fingerprints, runtime binary hashes, config, selected recommendation, UTC creation time and source revision. A canonical bundle digest protects the complete envelope.

Import verifies all embedded bytes and digests, validates fingerprint structure, checks the current model/hardware identity and local model/runtime binary hashes, and reruns the existing recommendation selector against current capabilities, supplied physical-gate attestations and visible GPU UUIDs. A stale identity/artifact or newly ineligible/reselected profile cannot be imported. The result is a suggested config with `application: not_applied`; this feature does not apply settings or launch inference. Bundles are evidence portability for matching identities, not a mechanism for transferring a tuned profile to a different GPU or model.

## Validation

- `python3 scripts/test_runtime_profile_bundle.py`: round trip, CLI round trip, bundle/capture tampering, binary mismatch and malformed fingerprint tests pass. The unittest runner also discovers the shared 26-test CLI fixture class, so it reports 31 tests total.
- `make test-runtime-config`: config 8, CLI 26, runner 5, Expert 6 and bundle 31 tests pass.
- `python3 -m py_compile scripts/runtime_profile_bundle.py scripts/test_runtime_profile_bundle.py`, Ruff, and Mypy pass.
- Schema validation, repository documentation checks and `git diff --check` are recorded with the phase commit.

## Files

- [Bundle contract](../formats/runtime-profile-bundle-v1.md)
- [Bundle schema](../formats/runtime-profile-bundle-v1.schema.json)
- [Import result schema](../formats/runtime-profile-import-v1.schema.json)
- [Exporter/importer](../../scripts/runtime_profile_bundle.py)
- [Tests](../../scripts/test_runtime_profile_bundle.py)
