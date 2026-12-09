# P1.122 Inkling per-tensor source role map

- **Date:** 2026-12-05
- **Status:** complete for exact metadata/source-role mapping; remains non-executable.
- **Input:** pinned IQ3_S 704-record inventory and the P1.39 full tensor/source contract.
- **Result:** 699 layer records map to their source-backed family graph roles; five global records map to exact loader roles. The map checks every record's shape, dimensionality, GGML type, absolute/relative offsets and byte size against P1.39. It stores hashes of both source inputs and rejects changed inventory, duplicate/missing family records, missing global roles, role drift, and any runtime-enabled claim.
- **Verification:** `python3 scripts/test_inkling_tensor_role_map.py` — 5 passed; `python3 scripts/inkling_tensor_role_map.py ...` — 704 roles, 699 layer / 5 global; `make docs-check` — passed.
- **Evidence:** [machine-readable role map](evidence/2026-12-05-p1-122-inkling-tensor-role-map.json), [test output](evidence/2026-12-05-p1-122-role-map-tests.txt), [checker](../../scripts/inkling_tensor_role_map.py), [tests](../../scripts/test_inkling_tensor_role_map.py), [source contract](evidence/2026-12-04-p1-39-full-tensor-contract.json).
- **Limitations:** metadata-only; no source weight payloads were processed. It does not implement tensor loading, inference, tokenizer/template, recurrent state, LoRA, or model-quality/performance validation. P0.7/P0.10 safety gates were not touched.

## Next

P1.123 validates the pinned architecture/runtime metadata against the model manifest. P1.61 remains blocked by T5500 network reachability.
