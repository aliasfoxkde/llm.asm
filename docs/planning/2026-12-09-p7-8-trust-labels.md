# P7.8 — Trust labels/moderation

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 0710bb7  
**Task:** P7.8 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Define trust labels/moderation. Submitted/protocol-valid/reproduced/attested semantics and human review.

## Trust labels

### Label definitions

#### 1. Submitted
- **Meaning:** Contributor submitted the artifact
- **Verification:** None (self-reported)
- **Trust level:** Low
- **Use case:** Initial submission, not yet validated

#### 2. Protocol-valid
- **Meaning:** Artifact passes schema validation and protocol checks
- **Verification:** Automated validator (P7.6)
- **Trust level:** Medium
- **Use case:** Validated artifact, ready for review
- **Requirements:**
  - Schema validation passes
  - Hash validation passes
  - Range validation passes
  - Formula validation passes
  - Identity validation passes

#### 3. Independently reproduced
- **Meaning:** Another party reproduced the results
- **Verification:** Human review + reproduction attempt
- **Trust level:** High
- **Use case:** Verified results, suitable for public dataset
- **Requirements:**
  - Protocol-valid status
  - At least one independent reproduction
  - Reproduction matches within tolerance
  - Human review approval

#### 4. Hardware-attested
- **Meaning:** Hardware identity verified with evidence
- **Verification:** Hardware attestation (e.g., TPM, secure boot)
- **Trust level:** Highest
- **Use case:** Attested results, suitable for marketing claims
- **Requirements:**
  - Independently reproduced status
  - Hardware attestation evidence
  - Signed attestation report
  - Human review approval

### Label progression
```
Submitted → Protocol-valid → Independently reproduced → Hardware-attested
```

Labels are cumulative: higher labels require all lower label requirements.

## Moderation process

### Automated checks (P7.6 validator)
- Schema validation
- Hash validation
- Range validation
- Formula validation
- Identity validation
- Duplicate detection

### Human review
- **Outlier detection:** Flag extreme values, unusual patterns
- **Quality review:** Check quality gate results
- **Reliability review:** Check failure/recovery data
- **Reproduction review:** Verify reproduction attempts
- **Approval/rejection:** Approve or reject with rationale

### Review criteria
1. **Schema compliance:** Does artifact match schema?
2. **Protocol compliance:** Does artifact follow protocol?
3. **Data quality:** Are measurements reasonable?
4. **Reproducibility:** Can results be reproduced?
5. **Hardware identity:** Is hardware identity clear?
6. **Privacy:** Is privacy preserved (no sensitive data)?

### Review workflow
1. Automated validation runs on PR
2. If validation fails: reject with error details
3. If validation passes: queue for human review
4. Human reviewer examines artifact
5. Human reviewer checks for outliers
6. Human reviewer approves or rejects
7. If approved: apply trust label
8. If rejected: provide rationale to contributor

### Reviewer requirements
- **Technical knowledge:** Understand benchmark protocols
- **Hardware knowledge:** Understand hardware configurations
- **Quality knowledge:** Understand quality gates
- **Privacy knowledge:** Understand privacy requirements
- **Impartiality:** No conflict of interest

## Label application

### Automatic labels
- **Submitted:** Applied on PR creation
- **Protocol-valid:** Applied when automated validation passes

### Manual labels
- **Independently reproduced:** Applied after human review + reproduction
- **Hardware-attested:** Applied after attestation evidence + human review

### Label storage
Store labels in artifact metadata:
```json
{
  "trust_labels": {
    "submitted": "2026-12-09T12:00:00Z",
    "protocol_valid": "2026-12-09T12:05:00Z",
    "independently_reproduced": "2026-12-10T14:00:00Z",
    "hardware_attested": null
  }
}
```

## Completion criteria

P7.8 is complete when:
1. ✅ Trust labels defined (submitted, protocol-valid, reproduced, attested)
2. ✅ Label semantics documented
3. ✅ Moderation process defined
4. ✅ Review criteria specified
5. ✅ Review workflow documented
6. ✅ Label application process defined

## Next steps

### P7.9: Deterministic dataset generator
- Build deterministic dataset generator
- Accepted records only, stable output, provenance links

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.6 offline validator](2026-12-09-p7-6-offline-validator.md)
- [P7.7 PR submission](2026-12-09-p7-7-pr-submission.md)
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
