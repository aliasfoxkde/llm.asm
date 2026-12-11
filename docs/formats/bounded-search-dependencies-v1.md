# Bounded-search dependencies v1

`llm.asm.bounded-search-dependencies-v1` records the inputs used to decide whether a prior measurement can be reused. It complements P4.10's immutable artifact store: artifact integrity proves the old bytes are intact, while dependency comparison decides whether those measurements still describe the requested test.

Every snapshot contains all declared dimensions. Use a stable SHA-256 for artifacts and canonical structured fingerprints; use the full source commit for `source_commit`. A `null` value means unknown. Unknown required dependencies invalidate that test. Missing or extra dimensions and malformed values are rejected.

## Selective invalidation

| Test record | Dependencies |
|---|---|
| `cpu_model_inference` | model quantization, adapter, tokenizer/template, runtime binary, source commit, CPU topology, memory policy |
| `gpu_model_inference` | model quantization, adapter, tokenizer/template, runtime binary, source commit, GPU identity/topology, driver, CUDA runtime, memory policy |
| `cpu_table_lookup` | table, runtime binary, source commit, CPU topology, memory policy |
| `gpu_table_lookup` | table, runtime binary, source commit, GPU identity/topology, driver, CUDA runtime, memory policy |

Only a changed or unknown declared dependency invalidates its test record. Therefore a GPU driver/topology change does not invalidate CPU measurements, a table update invalidates table lookup only, and model quantization or adapter changes invalidate model inference on both backends. The dependency registry is deliberately conservative and must be extended when a new test class or influential input is introduced.

Run `python3 scripts/bounded_search_invalidation.py --previous old.json --current new.json` to print the deterministic plan. The output lists changed dimensions, test records to rerun and records that remain reusable. It does not launch benchmarks or alter artifact files.

P4.10 archives created before structured snapshots do not gain fine-grained validity retroactively. They remain intact and verifiable, but consumers must supply a complete snapshot before using this selective policy. This utility reports invalidation; wiring it into automatic calibration/reuse is a later integration task.

Schema: [bounded-search-dependencies-v1.schema.json](bounded-search-dependencies-v1.schema.json). Implementation/tests: `scripts/bounded_search_invalidation.py` and `scripts/test_bounded_search_invalidation.py`.
