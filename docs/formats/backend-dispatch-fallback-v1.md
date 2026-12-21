# Backend dispatch/fallback contract v1

**Status:** proposed contract (P1-06). This document defines how the runtime selects a backend (CPU, GPU, hybrid) for a model and how it fails when the selected backend cannot execute a required operator. It is a design artifact: no `llm.asm` runtime consumes it yet. It builds on the existing [architecture capability schema](architecture-capability-v1.md) and does not replace it.

## Dispatch model

The runtime selects a backend by checking the model's architecture capability descriptor against the runtime's declared capabilities. The check is exact: every required operator, tensor type, and layout must be present in the backend's supported set. A partial match fails closed; no silent reinterpretation.

### Dispatch steps

1. **Load capability descriptor:** the model manifest references an architecture capability descriptor (P1-04). The descriptor lists required attention kinds, MoE routing, loop structure, state ownership, required kernels, and quantization formats.
2. **Check backend capabilities:** the runtime declares its supported operators, tensor types, and layouts. The check is exact: every required item must be present.
3. **Select backend:** if the check passes, the backend is selected. If the check fails, the runtime reports the first missing item and fails closed.
4. **Execute:** the backend executes the model. If an unsupported operator is encountered at runtime (not caught by the static check), the backend fails closed with a diagnostic naming the operator and the backend.

## Fallback policy

Fallback is explicit and observable. The runtime never silently reinterprets an unsupported tensor layout or operator.

### Fallback triggers

- **Static check failure:** the capability descriptor requires an operator or tensor type that the backend does not support. The runtime reports the missing item and fails before dispatch.
- **Runtime operator failure:** the backend encounters an unsupported operator at runtime. The backend fails closed with a diagnostic naming the operator and the backend.
- **Allocation overflow:** the planner cannot fit the peak lifetime for the selected backend. The request fails before dispatch with a diagnostic naming the category that overflowed.

### Fallback actions

- **Report and fail:** the runtime reports the failure and exits. No silent fallback to a different backend.
- **Explicit fallback:** the caller may request a different backend (e.g., CPU fallback when GPU is unavailable). The fallback is explicit in the request and is logged.
- **No automatic fallback:** the runtime never automatically falls back to a different backend. Automatic fallback would hide capability gaps and make debugging harder.

## Validation

This contract is validated by design review against the existing architecture capability schema and the atomic task register. No runtime tests are required at this stage; the contract is a planning artifact. Runtime enforcement will be tested when the dispatch logic is implemented.
