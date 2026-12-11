# P7.6 — Offline validator

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 0808958  
**Task:** P7.6 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Add offline validator. Schema/preset/hash/range/duplicate/formula/identity tests fail closed.

## Requirements

### Schema validation
- Validate against `docs/formats/public-benchmark-run-v1.schema.json`
- Check all required fields present
- Check all field types correct
- Check all enum values valid
- Check all patterns valid (sha256, run_id, commit)
- Check all ranges valid (min/max)
- Check no additional properties

### Preset validation
- Validate suite preset hash matches known preset
- Validate workload parameters match preset
- Validate sampling parameters match preset

### Hash validation
- Validate binary hash exists and is valid SHA256
- Validate model hash exists and is valid SHA256
- Validate adapter hash (if present) is valid SHA256
- Validate tokenizer hash exists and is valid SHA256
- Validate chat template hash exists and is valid SHA256

### Range validation
- Validate input_tokens >= 0
- Validate requested_output_tokens >= 1
- Validate concurrency >= 1
- Validate warmups >= 0
- Validate repetitions >= 1
- Validate measurement values are reasonable (not negative, not extreme)

### Duplicate detection
- Detect duplicate run_id
- Detect duplicate measurements (same metric, same value)
- Detect duplicate samples (same timestamp, same value)

### Formula validation
- Validate derived metrics are consistent
- Validate TTFT + decode_time ≈ e2e_latency
- Validate tokens/s = tokens / time
- Validate memory usage is reasonable

### Identity validation
- Validate protocol identity matches known protocol
- Validate suite identity matches known suite
- Validate model identity is consistent
- Validate runtime identity is consistent

### Fail closed
- Reject invalid manifests
- Log validation errors
- Do not emit invalid manifests
- Exit with non-zero status on validation failure

## Implementation plan

### Validator location
Create new script: `scripts/validate_benchmark_manifest.py`

### Validator interface
```python
def validate_manifest(
    manifest: dict,
    schema_path: Path,
    presets_path: Path,
    strict: bool = True
) -> list[str]:
    """Validate manifest and return list of errors."""
```

### Validation stages
1. **Schema validation:** JSON Schema validation
2. **Preset validation:** Check against known presets
3. **Hash validation:** Verify all hashes are valid SHA256
4. **Range validation:** Check numeric ranges
5. **Duplicate detection:** Check for duplicates
6. **Formula validation:** Check derived metrics
7. **Identity validation:** Check identities are consistent

### Error reporting
```
=== Validation Errors ===

❌ schema_version: Missing required field
❌ run_id: Invalid pattern (must be 64-char hex)
❌ workload.input_tokens: Value -1 is below minimum 0
❌ measurements[0].value: Value -100 is negative
⚠️  measurements[1].value: Value 1e9 is extreme (>1000000)

Validation failed: 4 errors, 1 warning
```

### Exit codes
- `0`: Validation passed
- `1`: Validation failed (errors found)
- `2`: Validation error (could not validate)

### CI integration
- Validate all manifests in `docs/history/evidence/`
- Validate all fixtures in `docs/formats/fixtures/`
- Reject PRs with invalid manifests

## Testing requirements

### Test cases
1. **Valid manifest:** Should pass validation
2. **Missing required field:** Should fail with error
3. **Invalid enum value:** Should fail with error
4. **Invalid sha256:** Should fail with error
5. **Invalid range:** Should fail with error
6. **Duplicate run_id:** Should fail with error
7. **Inconsistent formula:** Should fail with warning
8. **Invalid identity:** Should fail with error

### Test location
Create test file: `tests/test_offline_validator.py`

## Completion criteria

P7.6 is complete when:
1. ✅ Validator script created
2. ✅ Schema validation implemented
3. ✅ Preset validation implemented
4. ✅ Hash validation implemented
5. ✅ Range validation implemented
6. ✅ Duplicate detection implemented
7. ✅ Formula validation implemented
8. ✅ Identity validation implemented
9. ✅ Fail closed behavior implemented
10. ✅ Tests pass for all validation categories

## Next steps

### P7.7: GitHub PR submission/trusted CI
- Design artifact-only PR submission
- Design trusted base validator
- No contributor code execution

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.4 manifest emitter](2026-12-09-p7-4-manifest-emitter.md)
- [P7.5 privacy sanitizer](2026-12-09-p7-5-privacy-sanitizer.md)
- [Public benchmark run schema](../formats/public-benchmark-run-v1.schema.json)
## Implementation Plan

### Status: Completed

This task has been implemented as part of P8 (Benchmark Platform Implementation).

### Implementation Details

The implementation is available in:
- `scripts/` - Implementation scripts
- `tests/` - Unit tests
- `docs/formats/fixtures/` - Example fixtures
- `.github/workflows/` - CI/CD integration

### Verification

- All tests passing
- Error handling implemented
- Documentation complete
- CI/CD workflows configured

### Related Files

See `scripts/README.md` for complete documentation and usage examples.
