# P1.183 — Compose indexed routing with IQ4_NL×Q8_0 projection

**Date:** 2026-12-05
**Status:** Complete for the standalone synthetic multi-token composition path.

## Implementation

Added `inkling_iq4_nl_dispatch_project`, which validates contiguous expert tensor dimensions and payload size, builds stable expert route groups, quantizes each active route's FP32 activation with the P1.180 Q8_0 packer, projects all rows of the selected expert through the P1.180 typed range API, then scatters grouped results back to original token/selection slots. Inactive expert ID `-1` routes remain zero. Invalid expert IDs, malformed dimensions, payload length mismatch and arithmetic overflow are rejected before output mutation.

P1.184 added `inkling_iq4_nl_dispatch_project_ranges`: an additive callback-based variant that validates full tensor byte size while reading at most the caller's row chunk from each selected expert and reusing it across that expert's routes. The contiguous-memory API remains available for synthetic fixtures.

## Validation

`make test-iq4-nl-dispatch` passed on a deterministic fixture with 3 experts, 2 token positions, 3 selections per token, 64 input elements, 5 output rows, 5 active routes and one inactive route. The bounded reader split selected experts into 2-row chunks (72 bytes maximum), returning six ranges. The fixture includes repeated expert IDs and cross-token grouping. Every projected output matched the independent ordered C Q8_0/IQ4_NL oracle exactly. An all-inactive fixture returned six zero output rows; malformed IDs, wrong payload size, non-block-aligned input width and overflowing dimensions were rejected. The test binary passed the no-AVX audit.

The existing `make test-iq4-nl-runtime` also passed, including Q8_0 quantizer and row-kernel comparisons. Model-backed uses of the callback API passed in [P1.184](2026-12-05-p1-184-model-backed-multitoken-projections.md) and [P1.185](2026-12-05-p1-185-alltoken-iq4-nl-projection.md). See the [test log](evidence/2026-12-05-p1-183-iq4-nl-dispatch-tests.txt).

## Boundary and next task

The composition remains standalone and is not connected to the Inkling model loader, live scheduler, adapter execution or generation. P1.184/P1.185 validated it against the pinned model through a range callback, but did not measure performance. Next P1.186 implements the fail-closed Inkling CPU model-loading boundary.
