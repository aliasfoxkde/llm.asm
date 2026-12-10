# P7.7 — GitHub PR submission/trusted CI

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** d86bfa6  
**Task:** P7.7 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Design GitHub PR submission/trusted CI. Artifact-only PR, trusted base validator, no contributor code execution.

## Requirements

### Artifact-only PR
- **No code execution:** PR contains only data artifacts (JSON manifests, raw traces)
- **No shell commands:** No scripts, workflows, or executable code
- **No packages:** No dependencies, no install scripts
- **Data only:** JSON files matching schema

### Trusted base validator
- **Base branch code:** CI runs trusted base-branch code only
- **No contributor code:** Never execute contributor-provided code
- **Read-only validation:** Validator reads artifacts, does not modify them
- **Deterministic:** Same artifacts produce same validation results

### Validation workflow
1. Contributor submits PR with artifact-only changes
2. CI checks out base branch (trusted code)
3. CI runs validator on contributor's artifacts
4. CI validates schema, hashes, ranges, formulas
5. CI checks for duplicates and identity consistency
6. CI reports validation results
7. Human review for outliers and quality

### Security boundaries
- **No network access:** Validator runs offline
- **No file system writes:** Validator is read-only
- **No process spawning:** Validator does not spawn subprocesses
- **No environment access:** Validator does not read env vars

## Implementation plan

### PR structure
```
docs/history/evidence/
  2026-12-09-benchmark-run-<run-id>/
    manifest.json          # Schema-compliant manifest
    raw-trace.json         # Raw timing data
    artifacts/             # Optional: raw logs, traces
      trace-001.json
      trace-002.json
```

### CI workflow
```yaml
name: Validate Benchmark Artifacts
on:
  pull_request:
    paths:
      - 'docs/history/evidence/**'

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          ref: ${{ github.base_ref }}  # Trusted base branch
      
      - name: Validate artifacts
        run: |
          python scripts/validate_benchmark_manifest.py \
            docs/history/evidence/**/*.json
```

### Validation script
Use `scripts/validate_benchmark_manifest.py` from P7.6

### Human review
- Review outliers (extreme values, unusual patterns)
- Review quality gate results
- Review reliability data
- Approve or reject PR

## Completion criteria

P7.7 is complete when:
1. ✅ PR structure defined
2. ✅ CI workflow designed
3. ✅ Security boundaries documented
4. ✅ Validation workflow specified
5. ✅ Human review process defined

## Next steps

### P7.8: Trust labels/moderation
- Define trust labels (submitted, protocol-valid, reproduced, attested)
- Define moderation process

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.6 offline validator](2026-12-09-p7-6-offline-validator.md)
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
