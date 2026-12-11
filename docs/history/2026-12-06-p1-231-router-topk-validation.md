# P1.231 layer-11 MoE expert top-k validation

## Scope

Map and capture expert selection from the biased router scores at recurrent state slots 11, 29 and 41, using the pinned upstream CPU graph for the official Inkling IQ3_S artifact.

## Result

At every slot, the capture observed descending `ggml_argsort_top_k` directly over `ffn_moe_probs_biased`; the output callback is I32 `[8,8,1,1]`. This agrees with GGUF metadata (`expert_count=128`, `expert_used_count=8`). Across eight prompt tokens per slot, all 192 selected IDs are unique within each token, in range, descending by score and valid top-8 selections. The captured biased scores match the P1.230 values bitwise. Minimum top-8 boundary margins by slot are 0.0004987568, 0.0026798546 and 0.0015438497.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-231-validation.json)
- [Compressed raw callback capture](evidence/2026-12-06-p1-231-topk.tsv.gz)
- [Pinned source/build/run record](evidence/2026-12-06-p1-231-build.txt)
- [Capture source](../../scripts/reference/inkling_ffn_router_topk_capture.cpp)
- [Verifier](../../scripts/verify_inkling_ffn_router_topk_capture.py)
- [Deterministic verifier tests](../../scripts/test_inkling_ffn_router_topk_capture.py)

## Boundary and next work

This is upstream CPU reference evidence only. It does not validate `llm.asm` Inkling graph inference, expert weight gathering, expert FFN math, full generation, quality, performance, GPU or hybrid execution. Next atomic task: P1.232 — trace selected expert IDs into router-weight gathering and establish the callback/tensor contract before validating weight arithmetic.
