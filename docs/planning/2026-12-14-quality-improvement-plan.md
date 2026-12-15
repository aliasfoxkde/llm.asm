# Quality Improvement Plan - 2026-12-14

## Current State Assessment

### Strengths
- Comprehensive CI/CD: 14 GitHub Actions workflows covering lint, test, coverage, security, docs, release
- Test suite: 1024+ tests passing in scripts/, 253 tests in tests/
- Linting: ruff passes with project config (E, W, F, I, B, C4, UP, RUF)
- Type checking: mypy passes on CI-targeted files and tools/prototype/
- Documentation: extensive docs/ structure with research, tasks, history, planning

### Gaps Identified
1. **Test Coverage**: 50.2% (10501/20928 statements) - target 99% not met
   - Many audit scripts have 0% coverage (inkling-related audits)
   - GPU tests require CUDA hardware, can't run in CI
   - Server tests require running server instance

2. **Code Complexity**: 302 functions exceed McCabe complexity threshold of 10
   - Not enforced by project ruff config (C901 not selected)
   - Largest files: gen_t2_ptx.py (3557 lines), server.py (2143 lines)

3. **Type Safety**: 1058 mypy errors across 262 files in scripts/
   - Not checked by CI (CI only checks specific benchmark files and tools/prototype/)
   - Most errors are missing type annotations, not logic errors

4. **E2E Tests**: No browser-based e2e tests exist
   - tests/browser-wasm-webgpu/ has only index.html, no test files
   - No frontend UI to test yet (planning phase)

## Phased Improvement Plan

### Phase 1: Test Coverage Expansion (Priority: High)
**Goal**: Increase coverage from 50.2% to 75%+ in scripts/

**Tasks**:
1.1 Add tests for inkling audit scripts (audit_inkling_*.py)
   - These are read-only analysis tools, easier to test
   - Estimate: 20+ files, ~50 lines each = ~1000 statements

1.2 Add integration tests for server.py
   - Mock server responses, test request handling
   - Estimate: ~200 statements

1.3 Add tests for quantization scripts (gguf_*.py)
   - Test quantization/dequantization round-trips
   - Estimate: ~500 statements

1.4 Document GPU test requirements
   - Create scripts/test_gpu_requirements.md
   - Add skip markers for CUDA-dependent tests
   - Estimate: 1 hour

**Acceptance**: Coverage report shows 75%+ for scripts/

### Phase 2: Type Safety Improvement (Priority: Medium)
**Goal**: Reduce mypy errors from 1058 to <100 in scripts/

**Tasks**:
2.1 Add type annotations to function signatures
   - Focus on public APIs and frequently-called functions
   - Use mypy --strict incrementally
   - Estimate: 50+ files, ~10 annotations each

2.2 Fix type errors in critical paths
   - server.py, runtime_config_cli.py, benchmark scripts
   - Estimate: ~50 errors

2.3 Add mypy to CI for scripts/
   - Update .github/workflows/quality.yml
   - Start with --ignore-missing-imports
   - Estimate: 1 hour

**Acceptance**: mypy scripts/ shows <100 errors

### Phase 3: Code Complexity Reduction (Priority: Low)
**Goal**: Reduce complex functions from 302 to <100

**Tasks**:
3.1 Identify top 20 most complex functions
   - Use ruff C901 with threshold 15
   - Estimate: 1 hour analysis

3.2 Refactor top 10 complex functions
   - Extract helper functions
   - Simplify conditionals
   - Estimate: 2 hours per function = 20 hours

3.3 Enable C901 in ruff config with threshold 15
   - Update pyproject.toml
   - Estimate: 30 minutes

**Acceptance**: <100 functions exceed complexity 15

### Phase 4: E2E Test Infrastructure (Priority: Low, Future)
**Goal**: Prepare for browser-based testing when UI is implemented

**Tasks**:
4.1 Set up Playwright test infrastructure
   - Add playwright to dev dependencies
   - Create tests/e2e/ directory structure
   - Estimate: 2 hours

4.2 Create first e2e test for benchmark platform UI
   - Wait for UI implementation (P7 tasks)
   - Estimate: 4 hours

**Acceptance**: E2E test framework ready, first test passing

### Phase 5: Documentation and Process (Priority: Medium)
**Goal**: Improve documentation and development process

**Tasks**:
5.1 Add CONTRIBUTING.md updates
   - Document test requirements
   - Document linting/type checking expectations
   - Estimate: 1 hour

5.2 Create development setup guide
   - Document CUDA requirements for GPU tests
   - Document server setup for integration tests
   - Estimate: 1 hour

5.3 Add pre-commit hooks
   - ruff, mypy, pytest
   - Estimate: 1 hour

**Acceptance**: New contributor can set up dev environment in <30 minutes

## Task List for Transparency

### Completed (2026-12-14)
- [x] Audit repo state, remotes, CI, tooling
- [x] Commit baseline + push
- [x] Fix pre-existing issues (lint, tests, docs, hygiene)
- [x] Strict linting pass (ruff/mypy/pyproject)
- [x] Coverage measurement + gaps
- [x] E2E test validation
- [x] Code smell audit
- [x] Deep research: CI/CD best practices

### Next Actions
- [x] Write comprehensive phased plan doc (this document)
- [x] Commit + push all changes
- [x] GitHub release if applicable (v0.1.1 published with binaries, CHECKSUMS.txt, RELEASE_METADATA.json)

### Progress Log (2026-12-14, session 2)
- [x] tools/prototype/ coverage raised to 100% (769/769 statements, 76 tests)
- [x] Strict ruff config + repo-wide format pass (scripts/, tests/, tools/)
- [x] mypy type-narrowing fixes across scripts/ and tests/ (type: ignore with codes)
- [x] Root-level report clutter removed (moved to docs/ or deleted)
- [x] release.yml fixed: removed nonexistent build/asm-llm-server artifact,
      replaced deprecated actions/create-release + upload-release-asset with
      `gh release create` (single step, all assets)
- [x] quality.yml: codecov/codecov-action v3 -> v4 (actionlint: runner too old)
- [x] actionlint clean on all 14 workflows; all workflow YAML parses
- [x] Full test suite green: tests/ 207 passed + 14 skipped, 46 session tests,
      tools/prototype/ 76 passed
- Note: `act` dry-run cannot complete locally (catthehacker/ubuntu:full-latest
      image pull fails in this environment); workflow steps verified by running
      the underlying commands directly instead.

### Progress Log (2026-12-15, session 3)
- [x] Phase 2 complete: mypy scripts/ passes with 0 errors under project config
      (`--ignore-missing-imports --explicit-package-bases`, 672 source files);
      ruff check + ruff format --check pass on scripts/ (674 files)
- [x] Task 2.3: added `scripts-quality` job to .github/workflows/quality.yml
      (ruff check, ruff format --check, mypy on scripts/); actionlint clean
- [x] Refreshed make-target inventory (en-dash normalization); `make cpu-regression` green

### Future Work (Not This Session)
- [ ] Phase 1: Test coverage expansion
- [ ] Phase 3: Code complexity reduction
- [ ] Phase 4: E2E test infrastructure
- [ ] Phase 5: Documentation and process

## Success Metrics

| Metric | Current | Target (3 months) | Target (6 months) |
|--------|---------|-------------------|-------------------|
| Test coverage (scripts/) | 50.2% | 75% | 90% |
| mypy errors (scripts/) | 0 (2026-12-15) | <100 | <20 |
| Complex functions (C901>15) | ~50 | <30 | <10 |
| E2E tests | 0 | 5 | 20 |
| CI workflows | 14 | 14 | 15+ |

## Risks and Mitigations

1. **GPU test coverage**: CUDA hardware not available in CI
   - Mitigation: Document requirements, add skip markers, use GPU runners for specific tests

2. **Server integration tests**: Require running server
   - Mitigation: Mock server responses, use test fixtures

3. **Type annotation effort**: 1058 errors is large
   - Mitigation: Incremental adoption, focus on critical paths first

4. **Complexity refactoring**: Risk of introducing bugs
   - Mitigation: Ensure test coverage before refactoring, use characterization tests

## References

- [InferenceMAX: Open Source Inference Benchmarking](https://inferencex.semianalysis.com/blog/inferencemax-open-source-inference-benchmarking)
- [GitHub Actions Python testing](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
- [LLM Evals in CI/CD](https://www.eval.ninja/learn/llm-evals-ci-cd)
- Project CI workflows: .github/workflows/
- Project practices: docs/PRACTICES.md
