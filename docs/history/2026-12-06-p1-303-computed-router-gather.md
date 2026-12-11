# P1.303 computed router probability gather

## Scope

Gather selected router probabilities from the computed F32 probability rows using computed top-8 IDs. Validate the C operation against an independent indexed reference and the pinned P1.232 callback capture.

## Result

The baseline-safe C gather selected all 192 values across state slots 11/29/41 in row and top-k position order. At each slot, C output matched an independent indexed gather of the same computed probability rows bitwise. Computed IDs matched P1.231; computed gathered values matched P1.232 within `5e-7`, with `1.1921e-7` maximum error at each slot. The P1.232 captured GET_ROWS values also matched an independent `take_along_axis` gather from its captured probabilities and IDs bitwise.

Synthetic tests cover ordering, non-finite values, out-of-range IDs, invalid dimensions, aliasing and failure-atomic output. The integrated shared library passes the no-VEX/AVX audit. This is a CPU operator proof; normalization, weighted branch replacement, full runtime, GPU and performance remain out of scope.

## Evidence

- [Integrated validation JSON](evidence/2026-12-06-p1-303-validation.json)
- [C gather implementation](../../shared/inkling_router_gather.c) · [header](../../shared/inkling_router_gather.h)
- [Deterministic synthetic tests](../../scripts/test_inkling_router_gather.py)
- [Runtime adapter](../../scripts/inkling_router_runtime.py)
- [Controller/FFN entry point](../../scripts/verify_inkling_control_norm_ffn_branch.py)
- [AI work record](2026-12-06-ai-work-p1-303.md)

## Commands

- `make test-inkling-router-gather-kernel` — passed, three synthetic tests.
- `make test-inkling-router-gather INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` — passed; computed logits/probabilities/bias/IDs/gather through router-only CPU validation.
- `python3 -m py_compile scripts/inkling_router_runtime.py scripts/verify_inkling_control_norm_ffn_branch.py scripts/test_inkling_router_gather.py` — passed.
- `ruff check scripts/inkling_router_runtime.py scripts/verify_inkling_control_norm_ffn_branch.py scripts/test_inkling_router_gather.py` — passed.

## Next atomic task

P1.304 audits the pinned router-weight normalization reduction and rounding contract using the P1.233 graph/capture and pinned GGML CPU source. It will specify the F32 sum/epsilon/division semantics before the normalization kernel is implemented.
