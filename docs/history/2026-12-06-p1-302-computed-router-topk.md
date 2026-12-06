# P1.302 computed router top-k through the CPU FFN branch

## Scope

Compute router logits, sigmoid probabilities, model-bound selection bias, and top-8 IDs from the computed layer-11 FFN activation. Compare all route IDs with the pinned oracle and feed computed IDs through the established expert branch.

## Result

The computed biased F32 scores select exactly the pinned 192 IDs across state slots 11, 29 and 41. The minimum score margin between the eighth and ninth selected experts is positive at every slot: `4.9874e-4`, `2.6799e-3`, and `1.5438e-3`. Computed IDs drive the indexed expert branch; the 55,296-value input bridge, 192 routes, projection, weighted aggregation, recurrent convolution and replay checks pass. The router probability and biased-score maxima are each `1.1921e-7` against their captures.

The default capture-fed behavior remains opt-in compatible. This validates a connected CPU branch only; it does not establish a complete Inkling runtime, Qwen4 support, GPU execution, model quality or throughput.

## Evidence

- [Full validation JSON](evidence/2026-12-06-p1-302-validation.json)
- [Router runtime adapter](../../scripts/inkling_router_runtime.py)
- [FFN branch harness](../../scripts/verify_inkling_ffn_branch_harness.py)
- [Controller/FFN entry point](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- [C top-k operator and deterministic tests](../../shared/inkling_topk.c) · [tests](../../scripts/test_inkling_topk.py)
- [AI work record](2026-12-06-ai-work-p1-302.md)

## Commands

- `make test-inkling-computed-router-ffn INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` — passed; full connected controller/FFN/projection/aggregation/convolution/replay path.
- `make test-inkling-topk` — passed; 192 selected IDs match the pinned callback capture.
- `python3 -m py_compile scripts/inkling_router_runtime.py scripts/verify_inkling_ffn_branch_harness.py scripts/verify_inkling_control_norm_ffn_branch.py` — passed.
- `ruff check scripts/inkling_router_runtime.py scripts/verify_inkling_ffn_branch_harness.py scripts/verify_inkling_control_norm_ffn_branch.py` — passed.

## Next atomic task

P1.303 adds baseline-safe indexed gathering of selected router probabilities from the computed probability rows and computed IDs, then compares all gathered values with the P1.232 capture. Normalization and replacement of captured aggregation weights remain separate tasks.
