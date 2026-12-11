# P7.9 — Deterministic dataset generator

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** d6a1661  
**Task:** P7.9 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Build deterministic dataset generator. Accepted records only, stable output, provenance links, duplicate handling.

## Requirements

### Accepted records only
- **Filter by trust label:** Only include records with trust label >= protocol-valid
- **Exclude rejected:** Never include rejected records
- **Exclude invalid:** Never include records that fail validation
- **Audit trail:** Log which records were included/excluded and why

### Stable output
- **Deterministic:** Same inputs produce same outputs
- **Sorted:** Records sorted by run_id or timestamp
- **Consistent formatting:** JSON with consistent indentation and key order
- **Versioned:** Dataset version increments on changes

### Provenance links
- **Source artifact:** Link to original artifact in repository
- **Trust label:** Include trust label and timestamp
- **Validation status:** Include validation results
- **Reproduction links:** Link to reproduction attempts (if any)

### Duplicate handling
- **Detect duplicates:** Check for duplicate run_id
- **Resolve duplicates:** Keep latest version, mark older as superseded
- **Log duplicates:** Log duplicate detection and resolution
- **Prevent duplicates:** Reject PRs with duplicate run_id

## Implementation plan

### Generator location
Create new script: `scripts/generate_benchmark_dataset.py`

### Generator interface
```python
def generate_dataset(
    input_dir: Path,
    output_dir: Path,
    min_trust_label: str = "protocol-valid",
    version: str = None
) -> dict:
    """Generate deterministic dataset from accepted records."""
```

### Dataset structure
```
dataset/
  version.json              # Dataset version and metadata
  records/
    2026-12-09-run-001.json # Individual records
    2026-12-09-run-002.json
    ...
  index.json                # Index of all records
  provenance.json           # Provenance links
```

### Version management
- **Semantic versioning:** `dataset-v1.0.0`
- **Increment on changes:** Major (breaking), minor (new records), patch (fixes)
- **Changelog:** Document changes in each version

### Output format
```json
{
  "dataset_version": "dataset-v1.0.0",
  "generated_at": "2026-12-09T12:00:00Z",
  "record_count": 42,
  "records": [
    {
      "run_id": "abc123...",
      "trust_label": "protocol-valid",
      "trust_label_timestamp": "2026-12-09T12:05:00Z",
      "source_artifact": "docs/history/evidence/2026-12-09-run-001/manifest.json",
      "validation_status": "passed",
      "manifest": { ... }
    }
  ]
}
```

## Completion criteria

P7.9 is complete when:
1. ✅ Generator script created
2. ✅ Accepted records filter implemented
3. ✅ Stable output verified
4. ✅ Provenance links implemented
5. ✅ Duplicate handling implemented
6. ✅ Version management implemented

## Next steps

### P7.10: Static benchmark explorer
- Build static benchmark explorer
- Filters, cohorts, sample counts, distributions, run pages

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.8 trust labels](2026-12-09-p7-8-trust-labels.md)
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
