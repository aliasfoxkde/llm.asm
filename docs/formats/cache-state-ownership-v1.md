# Cache/state ownership interface v1

**Status:** proposed contract (P1-05). This document defines the ownership, lifecycle and isolation rules for model state (KV cache, recurrent state, convolution history, workspace). It is a design artifact: no `llm.asm` runtime consumes it yet. It builds on the existing [phase-specialized execution and state ABI](../architecture/phase-specialized-execution-and-state-abi.md) and does not replace it.

## Ownership model

Every state component has exactly one owner at any instant. Ownership is exclusive: no two concurrent operations may mutate the same component. The owner is identified by a logical session ID and a phase tag (prefill, decode, speculative-verify).

| Component | Owner scope | Lifetime | Mutation rule |
|---|---|---|---|
| KV cache (K, V) | Session + layer | Persistent per sequence | Append-only during decode; no in-place rewrite of committed rows |
| Recurrent state (R) | Session | Persistent per sequence | Overwrite at each step; no cross-session sharing |
| Convolution history (C) | Session | Persistent per sequence | Ring buffer; overwrite-before-read guaranteed by position logic |
| Workspace (prefill/decode) | Session + phase | Ephemeral per request | Allocated at request start; freed at request end; no hidden per-token allocation |
| Speculative draft state | Session + speculative boundary | Ephemeral | Tagged by boundary; invisible to committed state until accepted |

## Lifecycle

1. **Allocate:** at session start, the planner computes peak simultaneous lifetimes (weights + persistent state + workspace + draft workspace) and fails before dispatch if the allocation cannot fit. No silent system-memory spill.
2. **Use:** during prefill/decode, the owner appends or overwrites its components. No other operation may read or write the same component concurrently.
3. **Commit:** at turn boundary, committed state advances only after target verification succeeds. Speculative writes are tagged and not visible until accepted.
4. **Release:** at session end or fork, the owner releases its components. Forks may share immutable storage; each active branch has its own mutable working state.

## Session isolation

- Two sessions never share mutable state. They may share immutable model weights and immutable snapshots.
- A fork creates a new session ID; the parent's committed state is immutable and may be shared read-only.
- Speculative state from one session is never visible to another session.
- Cross-session state transfer requires an explicit bridge contract (see [state ABI §8](../architecture/phase-specialized-execution-and-state-abi.md#8-cross-model-state-transfer-contract)); no implicit sharing.

## Failure modes

- **Ownership violation:** two operations attempt to mutate the same component. The second fails closed with a diagnostic; no silent corruption.
- **Allocation overflow:** the planner cannot fit the peak lifetime. The request fails before dispatch with a diagnostic naming the category that overflowed.
- **Stale speculative read:** a read attempts to consume a speculative slot that was not accepted. The read fails closed; the slot is overwritten or invalidated before a future read can consume it.
- **Session leak:** a session ends without releasing its components. The planner detects the leak at the next allocation and reports it; no silent reuse.

## Validation

This contract is validated by design review against the existing state ABI doc and the atomic task register. No runtime tests are required at this stage; the contract is a planning artifact. Runtime enforcement will be tested when the state ABI is implemented.
