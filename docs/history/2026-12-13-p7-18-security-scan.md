# P7.18 — Automated security/dependency scan evidence

**Captured:** 2026-12-13 UTC
**Repository:** `aliasfoxkde/llm.asm`, branch `stable`
**Scope:** automatable portion of the P7.18 launch gate (code + dependency scanning).

## Code scanning (bandit)

Scanned the public-site generators and local-service prototypes:

- `scripts/generate_marketing_site.py`
- `scripts/generate_benchmark_explorer.py`
- `scripts/generate_runtime_dashboard.py`
- `scripts/pair_local_service.py`
- `scripts/webos_provider_mock.py`

Result: 1,237 lines scanned, **0 medium/high issues**. The only findings are 17
low-severity `B101:assert_used` reports. These are benign: the generators are
offline build tools, not network services, and the asserts are internal
invariants. No injection, deserialization, subprocess, or crypto issues were
found. All HTML output paths use `html.escape` for untrusted content.

## Dependency scanning (pip-audit)

- Project manifests (`requirements.txt`, `requirements-dev.txt`): **no known
  vulnerabilities**.
- The host's global Python environment reports many vulnerabilities in packages
  outside this project's dependency set (e.g. `torch`, `authlib`,
  `cryptography`); those are not project dependencies and are out of scope for
  this repository's launch gate.

## Threat modeling / privacy / legal

These require human review and are **not** completed by this record:

- Threat modeling of the public benchmark platform and CSR app.
- Privacy review of data collection/storage/transmission, privacy policy, and
  GDPR/CCPA compliance.
- Penetration testing and legal review.

P7.18 remains open until the human security/privacy/legal review and the public
launch checklist are completed. This record only documents the automatable
scan evidence.

## Reproduce

```sh
bandit scripts/generate_*.py scripts/pair_local_service.py scripts/webos_provider_mock.py
pip-audit --progress-spinner off -r requirements.txt -r requirements-dev.txt
```
