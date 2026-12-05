# P1.211 — Layer-11 attention path audit

## Result

The pinned Inkling graph uses indexed fused attention for the audited layer-11 passes. It does not expose this attention as a standalone `SOFT_MAX` followed by `MUL_MAT`. The model passes relative bias and positions through the `llm_graph_input_mem_hybrid_iswa_rel` overload; `build_attn_iswa_impl` calls `build_attn_mha` with a null dense `kq_b` plus a separate indexed bias table. With the context's automatic flash-attention mode enabled, the builder selects `GGML_OP_FLASH_ATTN_EXT`.

The GGML API attaches the zero sink at source slot 4 and indexed bias table/position indices at slots 6 and 7. The model's bias table is already the P1.210 table-minus-learned-sink output. The callback audit found exactly one fused node bound to each of the three P1.210 SUB outputs, and the evaluation callback observed all three. The targeted fused outputs have shape `[128,24,8]`; Q is F32 `[128,8,24]`, cached K/V are F16 `[128,256,8]`, the mask is F16 `[256,8]`, the zero sink is F32 `[24]`, the indexed bias is F32 `[1025,24,8]`, and the position indices are I32 `[256,8]`.

## Evidence and method

- Source revision: llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- CPU-only callback run: `n_gpu_layers=0`, one thread, fixed eight-token prompt `What is 1 + 1?`.
- Capture host: agent container `SWARMONE`, Debian 13, AMD Ryzen 7 5700U (8 cores/16 threads); this was not either target system.
- Source references: `src/models/inkling2.cpp` (`build_attn` inputs and table-minus-sink construction); `src/llama-graph.cpp` (`build_attn_mha`, `build_attn_iswa_impl`, and the hybrid-relative overload); `ggml/src/ggml.c` (`ggml_flash_attn_ext_add_sinks` and `ggml_flash_attn_ext_add_indexed_bias`).
- Runtime metadata: 48 fused-attention callback requests and 48 observations across the graph. The three selected layer-11 nodes are `node_2021`, `node_4609`, and `node_7714`.
- Deterministic validator: `python3 scripts/verify_inkling_attention_path_audit.py --model ... --trace ... --out ...` passed all source-slot and tensor-shape contracts.
- Raw graph/callback audit: [TSV trace](evidence/2026-12-05-p1-211-attention-path.tsv); [validation JSON](evidence/2026-12-05-p1-211-attention-path-validation.json); [validation output](evidence/2026-12-05-p1-211-validation.txt); [capture log](evidence/2026-12-05-p1-211-capture.txt.gz); [build record](evidence/2026-12-05-p1-211-build.txt).

## Scope boundary

This audits node selection and tensor bindings. It does not validate flash-attention arithmetic, output values, generation, adapter behavior, semantic quality, throughput, GPU execution, or hybrid scheduling. It corrects the capture target for the next task: validate the fused operator inputs and output against an independent dense attention reference. No GPU work was performed.

## Next task

P1.212 — capture the three selected fused attention nodes' Q/K/V, mask, bias indices/table, sink, and output; implement a bounded independent CPU reference and compare the selected output values. Keep runtime, model-quality, and performance claims closed.
