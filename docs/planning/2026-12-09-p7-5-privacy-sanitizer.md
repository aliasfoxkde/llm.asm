# P7.5 — Privacy sanitizer/export preview

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 586b088  
**Task:** P7.5 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Add privacy sanitizer/export preview. Allowlist and redaction tests for host/user/serial/path/IP/token/prompt/response.

## Requirements

### Allowlist approach
Only allow specific fields to be exported. All other fields are redacted by default.

### Redaction categories
1. **Host identifiers:** hostname, machine-id, serial number
2. **User identifiers:** username, user-id, email
3. **Network identifiers:** IP address, MAC address, DNS name
4. **File paths:** absolute paths, home directory, temp directory
5. **Tokens:** API keys, access tokens, refresh tokens
6. **Prompt/response:** actual prompt text, actual response text
7. **Environment:** environment variables, config files

### Export preview
- Show what will be exported before export
- Highlight redacted fields
- Allow user to review and confirm
- Log export decisions

### Default behavior
- **Redact by default:** All sensitive fields redacted
- **Explicit opt-in:** User must explicitly allow each field
- **Preview required:** Show preview before export
- **Audit log:** Log what was exported and what was redacted

## Implementation plan

### Sanitizer location
Create new script: `scripts/sanitize_benchmark_export.py`

### Sanitizer interface
```python
def sanitize_manifest(
    manifest: dict,
    allowlist: set[str],
    redact_prompt: bool = True,
    redact_response: bool = True,
    redact_paths: bool = True,
    redact_network: bool = True,
    redact_user: bool = True
) -> dict:
    """Sanitize manifest for export."""
```

### Allowlist fields
Safe to export by default:
- `schema_version`, `run_id`, `created_at`
- `protocol.id`, `protocol.version`
- `suite.id`, `suite.version`, `suite.scenario`
- `runtime.name`, `runtime.version`, `runtime.commit`
- `model.id`, `model.revision`, `model.quantization`
- `deployment.mode`, `deployment.backend`, `deployment.locality`
- `hardware.cpu.vendor`, `hardware.cpu.model`, `hardware.cpu.isa`
- `hardware.memory_gib`
- `workload.input_tokens`, `workload.requested_output_tokens`
- `workload.concurrency`, `workload.warmups`, `workload.repetitions`
- `measurements` (metric, unit, statistic, value)
- `quality.gate_result`
- `status`

### Redacted fields
Redacted by default:
- `hardware.cpu.serial`, `hardware.gpus[].serial`
- `deployment.os`, `deployment.kernel`
- `deployment.image_digest`
- `model.tokenizer_sha256`, `model.chat_template_sha256`
- `workload.trace_id`
- `contributor`, `notes`

## Testing requirements

### Test cases
1. **Host identifiers:** Verify hostname, machine-id redacted
2. **User identifiers:** Verify username, user-id redacted
3. **Network identifiers:** Verify IP, MAC redacted
4. **File paths:** Verify absolute paths redacted
5. **Tokens:** Verify API keys redacted
6. **Prompt/response:** Verify prompt/response redacted
7. **Allowlist:** Verify only allowlisted fields exported
8. **Preview:** Verify preview shows correct fields

### Test location
Create test file: `tests/test_privacy_sanitizer.py`

## Completion criteria

P7.5 is complete when:
1. ✅ Sanitizer script created
2. ✅ Allowlist defined
3. ✅ Redaction categories implemented
4. ✅ Export preview implemented
5. ✅ Tests pass for all redaction categories
6. ✅ Default behavior is redact-by-default

## Next steps

### P7.6: Offline validator
- Add schema/preset/hash/range/duplicate/formula/identity tests
- Fail closed on validation errors

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.4 manifest emitter](2026-12-09-p7-4-manifest-emitter.md)
- [Benchmark platform product plan](../planning/2026-12-09-benchmark-platform-product-plan.md)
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
