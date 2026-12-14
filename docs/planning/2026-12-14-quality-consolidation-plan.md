# Quality consolidation plan (2026-12-14)

**Status:** active. Owner: AI agent session. Branch: `stable`.
**Scope:** code quality, test coverage, documentation, CI/CD, accessibility, security scanning, repo hygiene, release.

## 1. Honest baseline (measured 2026-12-14)

| Area | Measured state | Target | Gap |
|---|---|---|---|
| Python tests | `tests/` 206 passed / 14 skipped; `tools/prototype` 64 passed | all pass, skips justified | 14 skips need cause + fix or documented exemption |
| Coverage (tested core) | `scripts/` overall 3% (654 scripts, most are one-shot verifiers); `tools/prototype` 86-100% | 99% on *tested core* modules; one-shot verifier scripts exempt by policy | define coverage policy, raise core modules |
| Lint (ruff) | 360 errors: E402×96, UP045×61, C408×35, E741×27, E701×21, F841×21, B007×17, UP031×17, UP006×15, invalid-syntax×14, B023×13, misc | 0 errors | root cause: `target-version = "py38"` while code uses 3.9+ syntax and CI runs 3.11 |
| Format (ruff format) | 94 files would reformat | 0 | run formatter |
| Types (mypy) | 1842 errors / 321 files (checked 672) | strict on tested core; documented exemption for one-shot scripts | phase it |
| Security scan (Aegis) | 10,575 findings in repo code; 142 crit/high — sampled: all false positives (float literals matching card/SSN patterns in `scripts/test_ptx.py`, oracle JSON, C++ capture files) | triaged baseline, 0 unexplained crit/high | create baseline + fix real ones |
| Local CI gate (GitForge) | `gitforge check` fails: assumes Rust workspace, no `Cargo.toml` | working local gate | configure or document; validate workflows with `act` |
| Repo hygiene | `.git` 193 MB with garbage object; evidence TSVs up to 18 MB tracked | gc clean; evidence policy documented | `git gc`, document |
| Accessibility | site/dashboard generated HTML unaudited | WCAG 2.1 AAA best-effort + manual checklist | audit + fix |
| Docs | `make docs-check` passes | keep passing | — |

**Key structural fact:** this repo is a C/asm inference project with a large Python tooling layer (654 scripts; 261 are `test_*` verifiers run via Makefile targets, not pytest). "99% coverage" is only meaningful for the *tested core*: `scripts/session/`, `scripts/` shared modules, `tools/prototype/`, site/dashboard generators. One-shot hardware verifiers (`verify_inkling_*`, `audit_inkling_*`) execute against real model artifacts on real hosts; unit-testing them without hardware would be fake coverage. Policy: exempt them, measure the core.

## 2. Phases and tasks

### Q0 — Baseline & plan (this document)
- [x] Q0.1 Measure tests, coverage, lint, types, Aegis, GitForge, hygiene.
- [x] Q0.2 Research CI/CD, WCAG AAA, strict-lint best practices.
- [x] Q0.3 Write and commit this plan.

### Q1 — Lint & format (mechanical, safe)
- [ ] Q1.1 Fix `pyproject.toml` `target-version` py38 → py311 (matches CI; resolves 14 invalid-syntax + enables UP045/UP006 autofix).
- [ ] Q1.2 `ruff check --fix` (safe fixes), then manual fixes for remainder (E741, F841, B007, B023, E701, B904, E731, F811, W293).
- [ ] Q1.3 `ruff format` the 94 files.
- [ ] Q1.4 Verify: `ruff check .` = 0, `ruff format --check .` = 0, `make cpu-regression` green.

### Q2 — Test suite health
- [ ] Q2.1 Resolve 14 skipped tests in `tests/`: fix or document exemption with reason.
- [ ] Q2.2 Run full `tests/` + `tools/prototype` suites; all green.
- [ ] Q2.3 Add `pytest-cov` config with core-module source list; measure core coverage.
- [ ] Q2.4 Raise core coverage to ≥99% where cheap (site generators, session modules); document remaining gaps as tasks.

### Q3 — Types & code smells
- [ ] Q3.1 Triage mypy: fix errors in tested core (`scripts/session/`, `tools/prototype/`, generators).
- [ ] Q3.2 Scope mypy config: strict for core, `ignore_errors` per-module for one-shot verifiers (documented, not silent).
- [ ] Q3.3 Code-smell pass on core: dead code, duplication, magic numbers (Aegis medium patterns: nested-callbacks, missing-limit in site JS).

### Q4 — Security & scanning
- [ ] Q4.1 Aegis: verify crit/high findings are false positives (sampled 2026-12-14: yes — float literals, oracle data, C++ payloads).
- [ ] Q4.2 Create Aegis baseline for accepted false positives; wire `aegis scan --baseline` into CI as non-blocking report.
- [ ] Q4.3 Fix any real findings (hardcoded IPs in docs are target-host references — verify context).

### Q5 — CI/CD & local gates
- [ ] Q5.1 `gitforge check`: configure for non-Rust repo or document limitation; get a working local gate.
- [ ] Q5.2 Validate workflows with `act` (lint, docs, coverage jobs that run on this host).
- [ ] Q5.3 CI best-practice pass: concurrency groups, pinned action SHAs/versions, caching, job timeouts.

### Q6 — Accessibility (WCAG 2.1 AAA, best-effort)
- [ ] Q6.1 Audit generated site/dashboard HTML: contrast ≥7:1, labels, focus, landmarks, alt text, resize 200%.
- [ ] Q6.2 Fix violations in generators (`generate_marketing_site.py`, `generate_runtime_dashboard.py`, csr shell).
- [ ] Q6.3 Document manual-check checklist (automated tools cover <50% of WCAG; AAA needs human review).

### Q7 — Hygiene & release
- [ ] Q7.1 `git gc --prune=now`; remove garbage object; confirm no tracked artifacts.
- [ ] Q7.2 Evidence-file policy: large TSVs are deliberate evidence; document in docs/history/README.
- [ ] Q7.3 Final `make cpu-regression` + `make docs-check` + pytest green.
- [ ] Q7.4 GitHub release if applicable (check release.yml triggers/versioning).
- [ ] Q7.5 Commit + push everything.

## 3. Out of scope / deferred (with reasons)
- Full mypy strictness across all 654 scripts: 1842 errors in one-shot verifiers; phased task list below, not this session.
- Unit tests for hardware verifiers: would require fake data (prohibited) or real hosts (gated by P0.7/P0.10).
- Deleting large evidence TSVs: they are cited by history records; deletion would break traceability.
- `act` full-suite run: QEMU/GPU jobs need hardware; only CPU-only jobs validated locally.

## 4. Deferred task list (next sessions)
| ID | Task | Blocked by |
|---|---|---|
| Q3.4 | mypy strict on `scripts/verify_*` batch 1 (10 files) | none, mechanical |
| Q3.5 | mypy strict on `scripts/verify_*` batch 2..N | Q3.4 |
| Q2.5 | pytest-ify remaining `scripts/test_*` verifiers that don't need hardware | none |
| Q6.4 | Manual WCAG AAA review with screen reader | human |
| Q5.4 | GitForge pipeline definition (`.gitforge.yml`) mirroring CI | Q5.1 |
