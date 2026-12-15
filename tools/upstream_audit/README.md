# Upstream audit tools

**Purpose:** Read-only Git lineage and drift analysis for the upstream lineage workstream.

## Tools

### git_lineage_analyzer.py

Read-only Git analyzer that:
- Accepts a repository path and explicit refs
- Computes ancestry/merge-base/ahead/behind where histories allow
- Reports unrelated histories rather than inventing a relationship
- Classifies changed paths into stable subsystem areas
- Emits versioned, deterministic JSON
- Never checks out, merges, rebases, resets, cherry-picks or edits the worktree
- Never fetches by default

**Usage:**
```bash
python3 tools/upstream_audit/git_lineage_analyzer.py \
  --repo /path/to/repo \
  --ref-a origin/main \
  --ref-b upstream/main \
  --output report.json
```

**Constraints:**
- Standard-library Python only
- No network access by default
- No worktree mutation
- Deterministic output (stable ordering)

## Schema

See `schema.json` for the output format definition.

## Testing

Run offline fixture tests:
```bash
python3 tools/upstream_audit/test_git_lineage_analyzer.py
```

Tests create temporary Git repositories with shared ancestry, independent histories, renames, deletions, path classes, missing refs and dirty worktrees. All tests run without network, GPU, NASM, NumPy or model artifacts.
