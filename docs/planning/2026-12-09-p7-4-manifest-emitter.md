# P7.4 — Local manifest/trace emitter

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 270d859  
**Task:** P7.4 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Add local manifest/trace emitter to benchmark harness. Offline deterministic output, artifact digests, raw timing, no inference changes.

## Requirements

### Offline deterministic output
- **Deterministic:** Same inputs produce same outputs
- **Offline:** No network calls during emission
- **Reproducible:** Can regenerate from same inputs
- **Atomic:** Write complete or not at all

### Artifact digests
- **Binary hash:** SHA256 of benchmark binary
- **Model hash:** SHA256 of model file
- **Adapter hash:** SHA256 of adapter file (if applicable)
- **Tokenizer hash:** SHA256 of tokenizer file
- **Chat template hash:** SHA256 of chat template

### Raw timing
- **Prefill time:** Time to first token
- **Decode time:** Time per output token
- **Total time:** End-to-end latency
- **Sample count:** Number of measurements
- **Spread:** IQR, MAD, or std dev

### No inference changes
- **Read-only:** Emitter does not modify inference code
- **Separate process:** Emission happens after inference completes
- **No side effects:** Emission does not affect benchmark results

## Implementation plan

### Emitter location
Create new script: `scripts/emit_benchmark_manifest.py`

### Emitter interface
```python
def emit_manifest(
    run_id: str,
    protocol: dict,
    suite: dict,
    runtime: dict,
    model: dict,
    deployment: dict,
    hardware: dict,
    workload: dict,
    measurements: list,
    quality: dict,
    reliability: dict,
    status: str,
    validation: dict,
    output_path: Path
) -> None:
    """Emit schema-compliant benchmark manifest."""
```

### Field mapping from current harness
Based on P7.3 gap analysis:

| Schema field | Source | Transformation |
|---|---|---|
| `schema_version` | Constant | `"llm.asm.public-run/v1"` |
| `run_id` | Generated | Random UUID, non-identifying |
| `created_at` | `date_utc` | Convert to ISO8601 |
| `protocol` | New | Add protocol identity |
| `suite` | New | Add suite identity + scenario |
| `runtime.name` | Constant | `"llm.asm"` |
| `runtime.version` | New | Add runtime version |
| `runtime.commit` | `source_commit` | Direct mapping |
| `runtime.binary_sha256` | `source_hashes.benchmark_binary_sha256` | Direct mapping |
| `runtime.build_profile` | Inferred | From build flags |
| `runtime.dirty_tree` | `source_tree_dirty_during_run` | Direct mapping |
| `model.id` | `fixture.model` | Direct mapping |
| `model.sha256` | `fixture.model_sha256` | Direct mapping |
| `model.quantization` | `fixture.weight_format` | Direct mapping |
| `deployment.mode` | Inferred | From context |
| `deployment.backend` | `backend` | Map to enum |
| `hardware.cpu` | `hardware.cpu` | Parse string |
| `hardware.memory_gib` | `hardware.memory_observed` | Parse string |
| `workload.input_tokens` | `fixture.prompt_tokens` | Direct mapping |
| `measurements` | New | Add from benchmark results |
| `status` | `result` | Map "PASS" → "completed" |

### Output format
JSON file matching `docs/formats/public-benchmark-run-v1.schema.json`

### Validation
- Validate output against schema before writing
- Fail closed if validation fails
- Log validation errors

## Completion criteria

P7.4 is complete when:
1. ✅ Emitter script created
2. ✅ Field mapping implemented
3. ✅ Artifact digests computed
4. ✅ Raw timing captured
5. ✅ Schema validation integrated
6. ✅ Deterministic output verified
7. ✅ No inference changes

## Next steps

### P7.5: Privacy sanitizer
- Add allowlist and redaction tests
- Test host/user/serial/path/IP/token/prompt/response

### P7.6: Offline validator
- Add schema/preset/hash/range/duplicate/formula/identity tests
- Fail closed on validation errors

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.3 harness mapping](2026-12-09-p7-3-harness-mapping.md)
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
