# P1.201 — Dynamic K/V convolution visits across core passes

- **Date:** 2026-12-05
- **Result:** complete; six model-backed captures validate dynamic K and V at full-attention core layer 11 across all three passes.
- **Capture:** extended the pinned CPU callback to select a layer-specific static convolution and BF16 projection occurrence. Each capture records the 8-token prompt activation, prior history, F32 static filter, BF16 projection bytes, dynamic projection input/output, layer, pass, slot and channel offset.
- **Visit mapping:** layer 11 passes 0/1/2 map to state slots 11/29/41. K uses `[0,1024)` and V uses `[1024,2048)` in each visit. Layer metadata confirms full attention and BF16 projection shapes.
- **Validation:** all six static filters and dynamic projection ranges match the source-hash-verified GGUF. C outputs match the independent F32 source equation within `2e-5`; updated history tails, out-of-slice sentinels, nonselected slots, bulk/two-chunk equality and reset/replay equality pass. Largest observed error is recorded per visit in the evidence summary.
- **Evidence:** [pass summary](evidence/2026-12-05-p1-201-pass-validation.txt), [K pass 0 trace](evidence/2026-12-05-p1-201-layer11-k-pass0.tsv.gz), [V pass 0 trace](evidence/2026-12-05-p1-201-layer11-v-pass0.tsv.gz), [capture build](evidence/2026-12-05-p1-201-capture-build.txt), [verifier/C tests](evidence/2026-12-05-p1-201-verifier-tests.txt), six capture logs and six per-visit validation JSON files.
- **Boundary:** validates dynamic K/V convolution at one full-attention core layer only. No full graph, adapter, generation, quality or performance claim.
- **Next:** P1.202, exercise all four convolution roles together in one shared recurrent state for a full-attention core visit (complete).
