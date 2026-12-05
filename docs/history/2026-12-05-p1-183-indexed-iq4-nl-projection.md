# P1.183 — Compose indexed routing with IQ4_NL×Q8_0 projection

**Date:** 2026-12-05
**Status:** Complete for the standalone synthetic multi-token composition path.

## Implementation

Added `inkling_iq4_nl_dispatch_project`, which validates contiguous expert tensor dimensions and payload size, builds stable expert route groups, quantizes each active route's FP32 activation with the P1.180 Q8_0 packer, projects all rows of the selected expert through the P1.180 typed range API, then scatters grouped results back to original token/selection slots. Inactive expert ID `-1` routes remain zero. Invalid expert IDs, malformed dimensions, payload length mismatch and arithmetic overflow are rejected before output mutation.

## Validation

`make test-iq4-nl-dispatch` passed on a deterministic fixture with 3 experts, 2 token positions, 3 selections per token, 64 input elements, 5 output rows, 5 active routes and one inactive route. The fixture includes repeated expert IDs and cross-token grouping. Every projected output matched the independent ordered C Q8_0/IQ4_NL oracle exactly. An all-inactive fixture returned six zero output rows; malformed IDs, wrong payload size, non-block-aligned input width and overflowing dimensions were rejected. The test binary passed the no-AVX audit.

The existing `make test-iq4-nl-runtime` also passed, including Q8_0 quantizer and row-kernel comparisons. See the [test log](evidence/2026-12-05-p1-183-iq4-nl-dispatch-tests.txt).

## Boundary and next task

This is a standalone composition/oracle path using synthetic expert weights. It is not connected to the Inkling model loader, live scheduler, adapter execution, generation or performance measurement. Next P1.184 applies it to P1.182's captured routes and bounded ranges from the exact pinned model artifact.
