# P1.190 — F32 recurrent R-state buffer owner

**Date:** 2026-12-05  
**Status:** Complete for bounded recurrent R-state storage lifecycle.

## Result

Added a C owner for caller-described F32 recurrent state with checked `slots * rows * elements * sizeof(float)` arithmetic. Allocation zeroes all storage. The API returns checked slot/row pointers and supports clearing one row, all rows for one slot, or the full allocation; destroy frees and zeroes the descriptor. Reinitializing a live owner is rejected.

The C regression fixture allocates the pinned 48-slot, 19968-element-per-slot layout (958464 float values; 3833856 bytes), verifies every element begins at zero, demonstrates independent reset of repeated physical-layer pass slots, checks multirow behavior, and rejects invalid dimensions, overflows, duplicate initialization and out-of-range access. `make test-inkling-state` passed, including the no-AVX binary audit; see the [test log](evidence/2026-12-05-p1-190-recurrent-state-tests.txt).

## Boundary and next step

This API owns recurrent R buffers only. It does not own K/V caches, serialize state, connect to the model loader, execute convolution, or run an Inkling graph. The next step is to compare one deterministic convolution-state transition and reset against the pinned upstream operator trace before connecting this owner to graph execution.
