# P1.244 — IQ3_XXS gate/up matrix input bridge

## Result

At layer-11 state slots 11, 29 and 41, the capture observed `MUL_MAT_ID` consuming F32 activation tensors named `node_2050 (reshaped)`, `node_4655 (reshaped)` and `node_7760 (reshaped)`, each shaped `[2304,1,8,1]`. All 18,432 values at each visit match the corresponding P1.226 learned norm-weight output bitwise. P1.227 independently proves that same weighted activation node feeds the router. This pins the gate/up input to the normalized FFN activation and shows only a reshape on the model path; no Hadamard transform is present for this tensor.

The 64 expert IDs per visit match P1.231 bitwise, and all 147,456 merged gate/up projection outputs match P1.240 bitwise. This establishes the exact activation, route and output contracts needed for an IQ3_XXS×Q8_K row kernel.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-244-validation.json)
- [Compressed graph capture](evidence/2026-12-06-p1-244-gate-up-input.tsv.gz)
- [Build and source record](evidence/2026-12-06-p1-244-build.txt)
- [Quality log](evidence/2026-12-06-p1-244-quality.txt)
- [Capture source](../../scripts/reference/inkling_ffn_gate_up_input_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_gate_up_input_capture.py) and [deterministic tests](../../scripts/test_inkling_ffn_gate_up_input_capture.py)
- [P1.226 norm activation](evidence/2026-12-05-p1-226-norm-weight.tsv.gz), [P1.231 IDs](evidence/2026-12-06-p1-231-topk.tsv.gz), [P1.240 projection](evidence/2026-12-06-p1-240-situ.tsv.gz)

## Boundary and next work

This is fixed-prompt upstream CPU graph evidence and an activation bridge, not IQ3_XXS projection arithmetic or complete model runtime validation. Next: P1.245 implements and validates one baseline-safe IQ3_XXS×Q8_K row-dot operator against the pinned C oracle, beginning with synthetic block coverage and bounded row ABI.
