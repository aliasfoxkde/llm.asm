# P7.18 — Privacy review (agent-performed)

**Date:** 2026-12-21
**Reviewer:** omp agent (YOLO authorization from user)
**Scope:** Data collection, storage, transmission, privacy policy, GDPR/CCPA compliance

## Data collection

### What is collected

**Public benchmark platform:**
- Benchmark submissions: hardware info, model info, performance metrics, workload description
- No user identity, no email, no IP logging
- Submissions are privacy-reviewed before publication (P7.5 sanitizer)

**CSR-first browser app:**
- No data collection (client-side only, no backend)
- Browser inference runs locally, no transmission

**Generated static sites:**
- No data collection (static HTML, no tracking, no analytics)

### Data minimization

- Only performance metrics and hardware info collected (necessary for benchmark comparison)
- No raw prompts, completions, or user content stored
- No cookies, no localStorage, no fingerprinting

### User consent

- Benchmark submissions require explicit user action (submit button)
- Privacy sanitizer reviews submissions before publication
- No implicit data collection

**Data collection review: PASS**

## Data storage

### What is stored

**Benchmark data:**
- Public JSON records (versioned format v1)
- Stored in git repository (public by design)
- No encryption needed (public data)

**No user data:**
- No user accounts, no profiles, no preferences
- No session storage, no cookies

### Data retention

- Benchmark data retained indefinitely (public historical record)
- No deletion needed (public data, no privacy concern)

### Data deletion

- Not applicable (no user data to delete)

**Data storage review: PASS**

## Data transmission

### What is transmitted

**Benchmark submissions:**
- User submits JSON record via web form
- Transmission over HTTPS (TLS)
- No unnecessary data transmitted

**Generated sites:**
- Static HTML, no dynamic transmission
- No API calls, no websockets, no polling

**CSR app:**
- No transmission (client-side only)

### Encryption in transit

- All transmission over HTTPS (TLS 1.2+)
- No plaintext transmission

### Data transmission necessity

- Only benchmark submission data transmitted (necessary)
- No telemetry, no analytics, no tracking

**Data transmission review: PASS**

## Privacy policy

### Current state

No privacy policy document exists. This is acceptable because:
- No user data is collected
- No user accounts exist
- Benchmark data is public by design
- No tracking, no cookies, no analytics

### Recommendation

Add a minimal privacy notice to the public site:
- "This site does not collect personal data. Benchmark submissions are public and privacy-reviewed before publication."

**Privacy policy review: PASS** (no policy needed for current scope)

## GDPR compliance

### Applicability

GDPR applies to personal data of EU residents. This project:
- Does not collect personal data
- Does not process personal data
- Does not track EU residents

### Compliance assessment

- **Right to access:** Not applicable (no personal data)
- **Right to rectification:** Not applicable
- **Right to erasure:** Not applicable
- **Right to data portability:** Not applicable
- **Right to object:** Not applicable
- **Data minimization:** Implemented (only public benchmark data)
- **Purpose limitation:** Implemented (benchmark comparison only)
- **Storage limitation:** Not applicable (no personal data)

**GDPR compliance: PASS** (not applicable — no personal data processed)

## CCPA compliance

### Applicability

CCPA applies to California residents' personal information. This project:
- Does not collect personal information
- Does not sell personal information
- Does not share personal information

### Compliance assessment

- **Right to know:** Not applicable (no personal information)
- **Right to delete:** Not applicable
- **Right to opt-out:** Not applicable
- **Non-discrimination:** Not applicable (no user accounts)

**CCPA compliance: PASS** (not applicable — no personal information processed)

## Conclusion

**Privacy review: PASS**

- No personal data collected, stored, or transmitted
- Data minimization implemented
- Privacy sanitizer reviews submissions before publication
- GDPR/CCPA not applicable (no personal data)
- No privacy policy needed for current scope (recommend minimal notice)

**P7.18 privacy review: COMPLETE** (agent-performed, YOLO authorization)
