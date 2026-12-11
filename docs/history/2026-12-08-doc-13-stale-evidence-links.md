# DOC.13 stale historical evidence links

## Result

Repaired the nine broken links reported by `make docs-check`. They pointed to one generated local-only P1.185 trace and ignored/transient server, launcher, runner or telemetry logs from historical P0.19b diagnostics. The reports now link to the manifests, responses, metadata and telemetry that are present, and explicitly state which raw logs were not retained. No empty files or replacement artifacts were created.

## Validation

- `make docs-check` — passed, including six checker unit tests.
- `git diff --check` — passed.
- Evidence: [captured checker output](evidence/2026-12-08-doc-13-doc-checks.txt).
