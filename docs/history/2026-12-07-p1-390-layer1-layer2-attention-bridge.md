# P1.390 — Layer-1 to layer-2 attention bridge

The fixed eight-token CPU capture links the layer-1 `l_out` callback to layer 2's current mixer state, learned query, state scores/probabilities, weighted output, and Q/K/V normalization inputs. Layer-1 `l_out` and the layer-2 current-state source both match the archived P1.389 output bitwise.

An independent F32 reference validates current-state RMS normalization (maximum absolute error `1.91e-6`), raw score dot products (`9.92e-5`), stable softmax (`2.98e-8`), and the weighted state mix exactly. The single query is repeated bitwise at all eight positions. Q/K/V RMS normalization and learned-weight inputs match exactly for all three projections. The pinned graph has two attention states, one query and scale `1/sqrt(2304)`.

- [Compressed capture](evidence/2026-12-07-p1-390-layer1-layer2-attention-bridge.tsv.gz).
- [Validation JSON](evidence/2026-12-07-p1-390-validation.json) and [T5500 state](evidence/2026-12-07-p1-390-t5500-state.txt).
- Reproduce with `make test-inkling-layer2-attention-bridge`; the archived capture was independently validated after compression and cross-checked against P1.389.
- Capture implementation: [C++ graph callback](../../scripts/reference/inkling_layer2_attention_bridge_capture.cpp); independent arithmetic checks: [Python offline validator](../../scripts/verify_inkling_layer2_attention_bridge.py).

The run used the T5500 Xeon X5675, CPU0 affinity, one inference thread and one batch thread, with GPU layers disabled and `CUDA_VISIBLE_DEVICES` empty. A post-run GPU snapshot showed GPU1 at 0% utilization and 0 MiB; GPU0 was at 0% and 14,855 MiB allocated by another process. These are capture-validation results for visit 0/slot 0, not full-generation, quantized Q/K/V projection, GPU, or performance results.
