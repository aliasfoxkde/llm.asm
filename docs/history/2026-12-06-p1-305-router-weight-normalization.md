# P1.305 computed CPU router-weight normalization

## Scope

Implement selected router-weight normalization using the source contract pinned in P1.304, then validate it from computed router outputs through P1.233's captured normalization boundary.

## Implementation

Added `inkling_router_normalize_f32`, a portable scalar C operator. It validates dimensions, pointers, overlap, epsilon, finite/nonnegative inputs and size overflow; computes into a temporary buffer so failure leaves output untouched; and applies the pinned sequential F64 row sum rounded once to F32, F32 epsilon addition, and F32 division. The integrated router harness now composes computed logits, sigmoid probabilities, catalog bias, top-k, gather and normalization. A CLI flag and Make target run this path. This work validates normalized outputs but does not route them into the expert aggregation stage.

## Result

Across state slots 11, 29 and 41, 192 normalized values match an independent oracle for the pinned arithmetic bitwise. Against P1.233 upstream normalized callback captures, maximum absolute error is `5.9604645e-8` and RMS errors are `1.75e-8` to `1.83e-8`. The slight nonzero difference is expected because the computed P1.303 gathered probabilities differ from captured upstream inputs by a few F32 bits; the acceptance comparison therefore uses the established `5e-7` numeric bound, while checking the new operator bitwise against its own arithmetic oracle.

## Validation

- `python3 scripts/test_inkling_router_normalize.py -v` — 3 synthetic tests passed.
- `make test-inkling-router-normalize INKLING_MODEL=/nas/Temp/llm.asm-models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` — passed; the integrated shared library passed no-VEX/AVX audit.
- Python byte compilation, Ruff and `git diff --check` — passed.

## Boundary and next step

This operator has not replaced captured normalized weights in downstream expert aggregation. No full model runtime, GPU or performance claim is made. Next atomic task: P1.306 — feed computed normalized weights into weighted expert aggregation and compare the composed branch against pinned references.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-305-validation.json)
- [C implementation](../../shared/inkling_router_normalize.c) and [header](../../shared/inkling_router_normalize.h)
- [Deterministic tests](../../scripts/test_inkling_router_normalize.py)
- [Computed router integration](../../scripts/inkling_router_runtime.py)
