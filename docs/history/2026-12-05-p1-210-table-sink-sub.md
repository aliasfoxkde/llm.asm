# P1.210 — Relative table minus sink broadcast

## Result

Validated the layer-11 table-minus-sink subtraction at recurrent slots 11, 29, and 41 using the pinned llama.cpp CPU graph and the P1.209 model-backed producer captures. The verifier follows the `GGML_OP_SUB` source pointer from each table `MUL_MAT` output and confirms a single matching subtraction for each visit. It checks the sink input against the P1.209 sink projection, then independently subtracts that projection from the P1.209 table output using F32 broadcast semantics.

All 24,600 final-token values per visit are bitwise equal to the independent result (maximum absolute error 0). The source shapes are `[1025,24,8]` and `[1,24,8]`, with output `[1025,24,8]`.

## Buffer alias finding

GGML aliases the subtraction destination to `src0` for these nodes. The evaluation callback runs after the operation, so reading `node->src[0]` then returns the subtraction output, not the original table producer values. This was observed at all three visits: captured `src0` equals the captured SUB output exactly, and differs from the P1.209 table output. The verifier therefore uses the validated P1.209 producer captures as the operands and treats the P1.210 capture as the result under test. The sink source is not overwritten and matches its P1.209 capture exactly.

## Evidence and reproducibility

- Pinned source: llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- Model: Inkling-2-Mini-GSQ-RCO-IQ3_S; SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- CPU-only capture: `n_gpu_layers=0`, one thread, eight-token prompt `What is 1 + 1?`.
- Validation: `python3 scripts/verify_inkling_table_sink_sub.py ...`; all three visit comparisons passed.
- Unit tests: `python3 scripts/test_verify_inkling_table_sink_sub.py -v` (2 passed).
- Build: `scripts/reference/inkling_table_sink_sub_trace.cpp` compiled against the pinned upstream build. The compiler reports only upstream API deprecation warnings for `llama_batch_get_one` and `llama_decode`.
- Raw captures: [slot 11](evidence/2026-12-05-p1-210-sub-pass0.tsv.gz), [slot 29](evidence/2026-12-05-p1-210-sub-pass1.tsv.gz), [slot 41](evidence/2026-12-05-p1-210-sub-pass2.tsv.gz).
- Structured result: [validation JSON](evidence/2026-12-05-p1-210-sub-validation.json).

## Scope boundary

This validates only broadcast subtraction. It does not validate attention score construction, softmax, value aggregation, full Inkling inference, adapters, semantic quality, performance, GPU execution, or hybrid scheduling. P0 GPU and T5500 physical safety gates remain unchanged.

## Next task

P1.211 audits the pinned layer-11 attention score, softmax, and value aggregation capture boundary before any additional model-backed validation.
