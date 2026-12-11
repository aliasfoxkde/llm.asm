# P4.11 — Selective bounded-search invalidation

**Captured:** 2026-12-09 UTC
**Repository:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
**Status:** dependency policy and deterministic comparison CLI implemented; table-driven coverage passed.

## Change

Added `scripts/bounded_search_invalidation.py` and the versioned dependency snapshot contract. Each measurement class declares its inputs: CPU/GPU model inference, and CPU/GPU table lookup. Comparing snapshots returns the changed dimensions, exact records to rerun, and records that remain reusable. Unknown required dimensions fail closed only for records that depend on them.

The table-driven matrix confirms that model quantization or adapter changes invalidate CPU and GPU model inference; table changes invalidate only table lookup; and GPU identity, topology, driver or CUDA runtime changes leave CPU results reusable. CPU topology changes leave GPU-only records reusable. Runtime/source/memory policy changes invalidate the relevant CPU and GPU records.

The CLI reads two complete snapshots and emits a deterministic JSON plan. It launches no benchmark and does not modify archived artifacts. The captured example changes only the driver fingerprint: both GPU records are marked for rerun while both CPU records remain reusable.

## Validation and evidence

- `scripts/test_bounded_search_invalidation.py`: seven tests, including a table-driven mutation of every declared dependency, unknown-value fail-closed behavior, malformed snapshots and CLI output.
- `make test-bounded-search`: planner, runner, CPU/GPU adapters, artifact store and invalidation suites passed.
- Ruff, formatting, focused mypy, `make docs-check` and `git diff --check` passed.
- [Dependency snapshot schema](../formats/bounded-search-dependencies-v1.schema.json), [format and dependency table](../formats/bounded-search-dependencies-v1.md), and [synthetic CLI evidence](evidence/2026-12-09-p4-11-invalidation/).

## Scope boundary

The P4.10 archives predate structured dependency snapshots. Their manifests retain aggregate model/hardware hashes and remain integrity-verifiable, but they cannot be retrospectively separated into quantization, adapter, table, driver and topology fingerprints. This change provides an explicit invalidation plan for records that carry the new snapshot; automatically attaching snapshots to every new artifact and enforcing the plan during artifact reuse is still integration work. No workload was run and no existing artifact was declared reusable or invalidated by inference.
