# U1 — Upstream lineage and drift-audit tooling

**Purpose:** make fork/upstream history observable without mutating a developer's active worktree.  
**Primary owner:** parallel upstream-portability agent.

- [ ] **U1.0 — Refresh source baseline and overlap map.** Re-query the fork's active branch, fork main, ryasrk main, alesha-pro main and open PR heads. Update source-lock.json with full SHA values, capture time and ahead/behind/merge-base results. **Acceptance:** report records full commit IDs and PR scopes; no mutable branch name is treated as an immutable source.
- [ ] **U1.1 — Define change-classification taxonomy.** Create a versioned schema and taxonomy for CPU engine, CPU ISA, PTX host, PTX kernels, SASS toolchain, SASS kernels, NVRM/Linux driver, UEFI/bare-metal, model/container format, quantization, tokenizer, server/API, scheduler/cache, accelerator backend, tests, build/docs and unrelated. **Acceptance:** representative paths have deterministic categories; unknown paths remain other.
- [ ] **U1.2 — Implement read-only Git lineage analyzer.** Add a small Python CLI under tools/upstream_audit/. Accept a repository path and explicit refs; use subprocess argument arrays, never shell interpolation; report ref SHA, merge-base, ahead/behind, changed paths, commit subjects and classification. **Acceptance:** default mode never invokes fetch, checkout, reset, merge, rebase, cherry-pick or write operations; HEAD, index, worktree and refs remain unchanged.
- [ ] **U1.3 — Add versioned JSON output.** Define schema_version, generated_at, repository identity, source pins, comparison results, path classifications, warnings and analyzer version. Stable ordering is mandatory. **Acceptance:** two runs on identical fixture refs are semantically identical aside from an explicitly documented timestamp.
- [ ] **U1.4 — Add offline fixture-repository tests.** Create temporary Git repositories with shared ancestry, independent histories, renames, deletions, path classes, missing refs and dirty worktrees. **Acceptance:** tests run without network, GPU, NASM, NumPy or model artifacts and prove that no worktree state is changed.
- [ ] **U1.5 — Add optional refresh only if justified.** If a fetch mode is added, make it opt-in, name exact remote/refspec, disable tags/prune by default and prove no working-tree/index mutation. **Acceptance:** documentation explains which Git metadata may change and how to run a fully offline audit.
- [ ] **U1.6 — Produce initial pinned drift report.** Run the analyzer against locked fork/upstream refs, attach JSON and summarized path-classification report. **Acceptance:** unrelated or non-ancestral histories are identified; no ahead/behind number is fabricated across unrelated histories.
- [ ] **U1.7 — Document maintenance and provenance.** Explain source-pin refresh, candidate diff review, license recording and decision lifecycle. **Acceptance:** another agent can reproduce the report without chat context.

## Implementation constraints

- Standard-library Python preferred.
- Keep the tool independent from production runtime and existing PTX capability scanner.
- Never execute upstream build scripts or source code.
- Never auto-merge, auto-cherry-pick or rewrite remotes.
- Output artifacts are created only at an explicitly supplied path; otherwise use stdout.
- Do not record credentials, local absolute paths, access tokens or sensitive environment data.

## Completion report

Record task ID, exact commit, files, Python/Git versions, test command/output, fixture coverage, source pins and unsupported comparisons.
