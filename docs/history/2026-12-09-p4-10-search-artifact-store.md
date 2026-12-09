# P4.10 — Persist and reuse bounded-search artifacts

**Captured:** 2026-12-09 UTC
**Repository:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
**Status:** implemented, exercised on existing CPU and GPU search results, and verified without rerunning probes.

## Change

Added `scripts/bounded_search_artifacts.py` and the `llm.asm.bounded-search-artifact-v1` format. The CLI archives an existing bounded CPU/GPU result and copies its raw probe logs into an atomic, immutable directory keyed by search inputs and run content. Its manifest carries source/runtime/tool hashes, hardware/model identity, probe policy and dimensions, all candidate configurations, best/near-best alternatives, descriptive repeatability summaries and per-log SHA-256 values.

The `verify` command checks the manifest, stored result, candidate summary, search identity and each raw log. The `reuse` command requires an exact artifact ID, can require expected hardware/model/runtime/source identities, and restores the stored result and raw logs without invoking an evaluator. Existing destinations are rejected. A descriptive `confidence` label reports repeat count and score variation; it is explicitly not a confidence interval or model-quality estimate. Reusing an artifact never applies its suggested configuration.

## Real search archives

Archived the completed P4.9b.2 T5500 CPU search and P4.9b.3 T5500 V100 GPU1 search. Each includes all nine original probe logs. The selected configurations and repeat summaries are:

| Search | Best | Repeatability summary | Near-best alternatives |
|---|---|---|---|
| Qwen3 CPU | six threads | 3 repeats; score CV 1.49%; moderate descriptive confidence | none in the planner's 5% band |
| Qwen3 V100 GPU1 | four threads | 3 repeats; score CV 0.054%; moderate descriptive confidence | 3, 6, 5 and 1 threads |

These preserve the original search conclusions and scores. They do not establish a newly measured optimum. The prior P4.9 reports remain the authoritative tok/s and hardware telemetry records.

Both archived artifacts passed `verify` and were restored with matching hardware, model, runtime-binary and source-commit identities. Each reuse returned `probes_replayed: 0`; the raw-log bytes also round-trip exactly in deterministic tests. No T5500 workload ran for P4.10.

## Validation

- `make test-bounded-search` passed: planner 11, runner 4, CPU adapter 1, GPU adapter 3 and artifact-store 7 tests.
- Ruff lint and format checks passed for the new module/tests; focused mypy passed.
- `make docs-check`, JSON parsing, real CPU/GPU archive/verify/reuse commands and `git diff --check` passed.
- Negative tests cover changed identity, existing output paths, missing raw logs, tampered result/manifest/logs, and missing selected candidates.

## Limits and evidence

The store is an explicit post-search step (`persist`), not an automatic side effect of the CPU/GPU evaluators. Search identity matching does not by itself prove current safety or quality; callers must pass current expected identity values and retain the existing capability and live-GPU gates for new probes. Selective per-dimension invalidation remains P4.11. No profile was automatically applied.

- [Format and CLI contract](../formats/bounded-search-artifact-v1.md)
- [CPU/GPU archives and reuse verification](evidence/2026-12-09-p4-10-search-store/)
- [Original CPU search](2026-12-09-p4-9b2-t5500-cpu-search.md) and [GPU search](2026-12-09-p4-9b3-t5500-gpu-search.md)
